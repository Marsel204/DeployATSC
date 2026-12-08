"""Backend integrity and preview/measurement isolation, without native GPU resources."""
from functools import partial
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest


def models(tmp_path):
    root=tmp_path/'models';root.mkdir(exist_ok=True)
    (root/'yolo11s_800_v1.pt').write_bytes(b'original weights')
    (root/'yolo11s_800_v1_fp16.engine').write_bytes(b'tested engine')
    metadata={'source_sha256':hashlib.sha256(b'original weights').hexdigest(),
              'engine_sha256':hashlib.sha256(b'tested engine').hexdigest(),
              'tensorrt_version':'test', 'compute_capability':[8,7],
              'batch':1,'imgsz':800,'precision':'fp16'}
    (root/'yolo11s_800_v1_fp16.engine.json').write_text(json.dumps(metadata))
    return root


def selector(monkeypatch):
    from src.perception import observation_model as module
    monkeypatch.setattr(module,'runtime_error',lambda metadata,device:None)
    monkeypatch.delenv('ATSC_DETECTOR_BACKEND',raising=False)
    return module


def test_valid_engine_selected_and_original_remains_available(tmp_path,monkeypatch):
    module=selector(monkeypatch);root=models(tmp_path)
    selected=module.select_model(root)
    assert selected['path']==str(root/'yolo11s_800_v1_fp16.engine')
    assert selected['backend']=='tensorrt'
    assert selected['imgsz']==800
    assert module.select_model(root,backend='pytorch')['path']==str(root/'yolo11s_800_v1.pt')
    assert module.select_model(root,device='cpu')['backend']=='pytorch'


@pytest.mark.parametrize('file',['yolo11s_800_v1.pt','yolo11s_800_v1_fp16.engine'])
def test_stale_or_modified_engine_binding_is_rejected(tmp_path,monkeypatch,file):
    module=selector(monkeypatch);root=models(tmp_path)
    (root/file).write_bytes(b'different')
    assert module.select_model(root)['backend']=='pytorch'
    with pytest.raises(ValueError,match='hash'):module.select_model(root,backend='tensorrt')


def test_incompatible_runtime_and_missing_engine_have_explicit_fallback(tmp_path,monkeypatch):
    module=selector(monkeypatch);root=models(tmp_path)
    wrong=json.loads((root/'yolo11s_800_v1_fp16.engine.json').read_text())
    wrong['imgsz']=640
    (root/'yolo11s_800_v1_fp16.engine.json').write_text(json.dumps(wrong))
    assert module.select_model(root)['backend']=='pytorch'
    with pytest.raises(ValueError,match='800'):module.select_model(root,backend='tensorrt')
    wrong['imgsz']=800
    (root/'yolo11s_800_v1_fp16.engine.json').write_text(json.dumps(wrong))
    monkeypatch.setattr(module,'runtime_error',lambda metadata,device:'different TensorRT runtime')
    choice=module.select_model(root)
    assert choice['backend']=='pytorch' and 'TensorRT' in choice['reason']
    with pytest.raises(ValueError,match='runtime'):module.select_model(root,backend='tensorrt')
    (root/'yolo11s_800_v1_fp16.engine').unlink()
    assert module.select_model(root)['backend']=='pytorch'
    with pytest.raises(ValueError):module.select_model(root,backend='tensorrt')


def test_partial_native_factory_selects_engine_but_injected_factory_stays_isolated(tmp_path,monkeypatch):
    module=selector(monkeypatch);root=models(tmp_path)
    from src.perception.detector_tracker import DetectorTracker
    assert module.model_for_factory(root,partial(DetectorTracker,device='cuda:0'))['backend']=='tensorrt'
    assert module.model_for_factory(root,partial(DetectorTracker,device='cpu'))['backend']=='pytorch'
    assert module.model_for_factory(root,lambda *a,**kw:None)['backend']=='injected'


def test_single_frame_engine_guard_and_device_selection(monkeypatch):
    from src.perception.detector_tracker import DetectorTracker
    monkeypatch.setattr(DetectorTracker,'_load_model',lambda self:None)
    tracker=DetectorTracker('test.engine',device='cuda:0')
    calls=[]
    tracker.model=SimpleNamespace(track=lambda **kw:calls.append(kw) or [])
    frame=np.zeros((20,20,3),np.uint8)
    with pytest.raises(ValueError,match='one frame'):tracker.track([frame,frame])
    assert not calls
    tracker.track([frame])
    assert calls[0]['device']=='cuda:0'


def test_throttled_camera1_preview_does_not_throttle_capture_frame(monkeypatch,request):
    import src.ui.observation_session as module
    from src.ui.observation_session import ObservationSession
    session=ObservationSession.__new__(ObservationSession)
    session.lock=threading.RLock();session.applied_state='running'
    session.jpeg_frames={};session.clean_frames={};session.clean_jpeg_cache={};session.frame_times={}
    session.preview_width=640;session.preview_published_at={};session.storage_suspended=True
    session.runtime={'system':{'preview_frames':0}}
    session.engine=SimpleNamespace(observe_system_frame=lambda *a,**kw:True)
    session._render=lambda role,frame,tracks:frame.copy()
    session.run_id='throttled-preview';session._start_previews();request.addfinalizer(session._stop_previews)
    clock=[0.];monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    encodes=[];original=module.cv2.imencode
    monkeypatch.setattr(module.cv2,'imencode',lambda *a,**kw:encodes.append(a[1].shape) or original(*a,**kw))
    for seq in range(1,7):
        clock[0]=seq/1000
        packet=SimpleNamespace(role='system',frame=np.full((540,960,3),seq,np.uint8),
            sequence=seq,timestamp=seq/30,source_timestamp=seq/30,timestamp_origin='presentation_time')
        session._observe_camera1(packet,packet.frame,0)
    with session.preview_condition:assert session.preview_condition.wait_for(lambda:session.preview_completed.get('system',0)>=1,timeout=2)
    assert len(encodes)==1
    assert encodes[0]==(360,640,3)
    assert session.camera1_latest['sequence']==6
    assert session.camera1_latest['frame'][0,0,0]==6
    assert session.runtime['system']['preview_frames']==6
    # Calibration continues to read the latest full-size clean image.
    clean=module.cv2.imdecode(np.frombuffer(session.jpeg('system',clean=True),np.uint8),1)
    assert clean.shape==(540,960,3) and abs(int(clean[0,0,0])-6)<=1


def test_real_session_binds_engine_and_weights_without_background_camera1_inference(tmp_path,monkeypatch,video_factory):
    import src.ui.observation_session as module
    import src.perception.detector_tracker as detector_module
    from src.perception.detector_tracker import DetectorTracker
    from src.ui.observation_session import ObservationSession
    from test_observation_sessions import FakeANFIS,run_payload
    selector(monkeypatch)
    root=models(tmp_path)
    (root/'anfis_sugeno.onnx').write_bytes(b'fake anfis')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(detector_module,'_still_predictor_type',lambda:object)
    made=[]
    seen_imgsz=[]
    def load(self):
        calls=[]
        seen_imgsz.append(self.imgsz)
        self.model=SimpleNamespace(names={0:'motorcycle',1:'car',2:'bus',3:'truck'},
            predictor=SimpleNamespace(device='synthetic:cuda',model=SimpleNamespace(fp16=False),args=SimpleNamespace(half=False)),
            track=lambda **kw:calls.append('track') or [SimpleNamespace(boxes=None)],
            predict=lambda **kw:calls.append('predict') or [SimpleNamespace(boxes=None)])
        made.append(calls)
    monkeypatch.setattr(DetectorTracker,'_load_model',load)
    session=ObservationSession(run_payload(video_factory),tmp_path/'runs',anfis_factory=FakeANFIS)
    try:
        assert made==[[],['track']]
        assert seen_imgsz==[800,800]
        manifest=json.loads((session.store.directory/'manifest.json').read_text())
        assert manifest['model_hashes']['yolo11s_800_v1_fp16.engine']==hashlib.sha256(b'tested engine').hexdigest()
        assert manifest['model_hashes']['yolo11s_800_v1.pt']==hashlib.sha256(b'original weights').hexdigest()
        assert manifest['detector_selection']['backend']=='tensorrt'
        precision=manifest['execution']['detectors']['acquisition']
        assert precision['effective_precision']=='fp32' and precision['precision_scope']=='input_tensor'
        assert precision['engine_build_precision']=='fp16_enabled'
        session.predict('one-frame');session.engine.predictions.await_idle()
        assert made==[['predict'],['track']]
        assert session.telemetry()['predictions'][0]['camera_analysis']['inference_calls']==1
    finally:session.stop()


def test_legacy_final_pt_config_resolves_to_v1_800px(tmp_path,monkeypatch,video_factory):
    import src.ui.session_manager as sm
    cfg=json.loads((Path(sm.CORE_ROOT)/'configs/custom_simpang5_jamika.json').read_text())
    cfg['system']['model_path']='models/Final.pt'
    cfg_path=tmp_path/'legacy_cfg.json'
    cfg_path.write_text(json.dumps(cfg))
    seen=[]
    class StubDetector:
        def __init__(self,path,conf_threshold=0.28,imgsz=640,**kw):
            seen.append((path,imgsz))
        def track(self,frames,timestamp=None):return [[] for _ in frames]
        def update_velocities(self,*args,**kwargs):pass
    monkeypatch.setattr(sm,'DetectorTracker',StubDetector)
    monkeypatch.setattr(sm,'ANFISInferenceEngine',lambda *a,**kw:SimpleNamespace())
    monkeypatch.setattr(sm,'ATSCDecisionEngine',lambda *a,**kw:SimpleNamespace(evaluate=lambda *a,**kw:SimpleNamespace(t_anfis_sec=30.0)))
    session=sm.ReplaySession('legacy-check',str(video_factory('clip.mp4')),str(cfg_path),step_mode=True)
    try:
        assert seen==[(str(Path(sm.CORE_ROOT)/'models/yolo11s_800_v1.pt'),800)]
    finally:
        session.stop()
    custom_cfg=dict(cfg,system={**cfg['system'],'model_path':'/mnt/checkpoints/Final.pt'})
    custom_path=tmp_path/'custom_cfg.json'
    custom_path.write_text(json.dumps(custom_cfg))
    seen.clear()
    custom_session=sm.ReplaySession('custom-check',str(video_factory('clip2.mp4')),str(custom_path),step_mode=True)
    try:
        assert seen==[('/mnt/checkpoints/Final.pt',640)]
    finally:
        custom_session.stop()
