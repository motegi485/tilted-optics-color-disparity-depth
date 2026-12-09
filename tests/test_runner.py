"""realtime/runner.py の HW 非依存テスト（合成 numpy 配列・tmp_path のみ）。"""
import json
import threading

import cv2
import numpy as np
import pytest

import config
from core.params import DepthParams
from realtime.camera import FrameSource, StillImageSource
from realtime.runner import (
    _ensure_session_dirs,
    _LatestFrameSlot,
    _open_video_writer,
    _session_video_paths,
    _SessionVideoRecorder,
    _write_session_meta,
    compose_live_view,
    draw_colorbar,
    hold_valid,
    run,
    to_colormap,
)


# ===== to_colormap =====

def test_to_colormap_nan_becomes_black_and_input_unchanged():
    depth = np.array([[np.nan, 100.0], [5000.0, 25000.0]], dtype=np.float32)
    depth_copy = depth.copy()

    color = to_colormap(depth, vmin=0.0, vmax=50000.0)

    assert color.shape == (2, 2, 3)
    assert color.dtype == np.uint8
    assert tuple(int(c) for c in color[0, 0]) == (0, 0, 0)   # NaN -> 黒
    np.testing.assert_array_equal(depth, depth_copy)          # 元配列は不変(NaN も == で一致扱い)


def test_to_colormap_finite_values_not_black():
    depth = np.array([[25000.0]], dtype=np.float32)
    color = to_colormap(depth, vmin=0.0, vmax=50000.0)
    assert tuple(int(c) for c in color[0, 0]) != (0, 0, 0)


def test_to_colormap_out_of_range_is_black_like_nan():
    """範囲外（z <= vmin、z >= vmax）は端の色にクランプせず、NaN と同じ黒（無効）にする。"""
    depth = np.array([[-5.0, 0.0, 1.0, 4999.0, 5000.0, 9000.0, np.nan, np.inf]], dtype=np.float32)
    color = to_colormap(depth, vmin=0.0, vmax=5000.0)
    black = (0, 0, 0)
    assert [tuple(int(c) for c in color[0, i]) == black for i in range(8)] == \
        [True, True, False, False, True, True, True, True]


def test_to_colormap_matches_reference_formula_in_range():
    """範囲内の画素の色は、固定スケール＋反転 JET の素直な実装と一致する（高速化の回帰）。"""
    rng = np.random.default_rng(0)
    depth = rng.uniform(1.0, 4999.0, (20, 30)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.3] = np.nan
    expected = cv2.applyColorMap(
        255 - np.clip((np.nan_to_num(depth, nan=0.0) - 0.0) / 5000.0 * 255.0, 0, 255).astype(np.uint8),
        cv2.COLORMAP_JET)
    expected[np.isnan(depth)] = 0
    np.testing.assert_array_equal(to_colormap(depth, 0.0, 5000.0), expected)


def test_to_colormap_vmax_le_vmin_raises():
    """vmax <= vmin は正規化が破綻するため raise。"""
    depth = np.array([[1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        to_colormap(depth, vmin=100.0, vmax=100.0)
    with pytest.raises(ValueError):
        to_colormap(depth, vmin=100.0, vmax=50.0)


# ===== valid-hold・ライブ表示の合成 =====

def test_hold_valid_fills_nan_from_newest_history_first():
    cur = np.array([[np.nan, 1.0, np.nan, np.nan]], dtype=np.float32)
    newer = np.array([[2.0, 9.0, np.nan, np.nan]], dtype=np.float32)
    older = np.array([[7.0, 8.0, 3.0, np.nan]], dtype=np.float32)
    cur_copy, newer_copy, older_copy = cur.copy(), newer.copy(), older.copy()

    out = hold_valid(cur, [newer, older])

    # 現在の有効値は変えず、無効の画素だけを新しい履歴から順に埋める
    np.testing.assert_array_equal(out, np.array([[2.0, 1.0, 3.0, np.nan]], dtype=np.float32))
    for arr, orig in ((cur, cur_copy), (newer, newer_copy), (older, older_copy)):
        np.testing.assert_array_equal(arr, orig)        # 入力は書き換えない


def test_hold_valid_without_history_returns_equal_copy():
    cur = np.array([[np.nan, 1.0]], dtype=np.float32)
    out = hold_valid(cur, [])
    np.testing.assert_array_equal(out, cur)
    assert out is not cur


_H, _W = config.IMAGE_SIZE[1], config.IMAGE_SIZE[0]   # 処理解像度の (H,W)。数値は config から導く


def test_compose_live_view_puts_input_left_and_depth_right():
    proc = np.full((_H, _W, 3), 40, dtype=np.uint8)
    panel = np.full((_H, _W, 3), 200, dtype=np.uint8)
    view = compose_live_view(proc, panel, hold_on=True, show_overlay=False)
    assert view.shape == (_H, 2 * _W, 3) and view.dtype == np.uint8
    assert tuple(int(c) for c in view[_H // 2, 100]) == (40, 40, 40)          # 左: 入力画像
    assert tuple(int(c) for c in view[_H // 2, _W + 100]) == (200, 200, 200)  # 右: 距離マップ
    # 入力は書き換えない
    assert int(proc.max()) == 40 and int(panel.min()) == 200


def test_compose_live_view_overlay_toggles_hint_text():
    proc = np.zeros((_H, _W, 3), dtype=np.uint8)
    panel = np.zeros((_H, _W, 3), dtype=np.uint8)
    on = compose_live_view(proc, panel, hold_on=True, show_overlay=True)
    off = compose_live_view(proc, panel, hold_on=True, show_overlay=False)
    assert on[:40, :_W].any()             # 操作ヒントが入力画像の上部に描かれる
    assert not off[:40, :_W].any()        # 非表示なら描かれない
    assert not on[:40, _W:].any()         # 操作ヒントは入力画像の幅に収まり、距離マップ側へはみ出さない


# ===== draw_colorbar =====

def test_draw_colorbar_vmax_le_vmin_raises():
    img = np.zeros((_H, _W, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        draw_colorbar(img, vmin=100.0, vmax=100.0)
    with pytest.raises(ValueError):
        draw_colorbar(img, vmin=100.0, vmax=50.0)


def test_draw_colorbar_num_ticks_below_2_raises():
    img = np.zeros((_H, _W, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        draw_colorbar(img, vmin=0.0, vmax=50000.0, num_ticks=1)


def test_draw_colorbar_too_small_image_raises():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        draw_colorbar(img, vmin=0.0, vmax=50000.0)


def test_draw_colorbar_preserves_shape_and_dtype_and_draws_in_place():
    img = np.zeros((_H, _W, 3), dtype=np.uint8)
    before_id = id(img)

    draw_colorbar(img, vmin=0.0, vmax=50000.0)

    assert img.shape == (_H, _W, 3)
    assert img.dtype == np.uint8
    assert id(img) == before_id
    assert img.any()                                   # 何かしら描画されている


def test_draw_colorbar_near_red_at_bottom_far_blue_at_top():
    """近距離(赤)をバー下端、遠距離(青)をバー上端に置く仕様。"""
    img = np.zeros((_H, _W, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    x_in_bar = w - 12                                   # バー内側の列（margin_right=6, bar_w=16 前提）

    draw_colorbar(img, vmin=0.0, vmax=50000.0)

    top_color = img[20, x_in_bar]                       # 上端寄り
    bottom_color = img[h - 20, x_in_bar]                 # 下端寄り
    # BGR 順。赤は R(index2) が高く B(index0) が低い／青はその逆（to_colormap と同じ反転JET規約）。
    assert int(bottom_color[2]) > int(bottom_color[0])   # 下端: 赤寄り(近距離)
    assert int(top_color[0]) > int(top_color[2])         # 上端: 青寄り(遠距離)


# ===== _ensure_session_dirs（セッションディレクトリの分離・上書き防止） =====

def test_ensure_session_dirs_creates_new_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")

    captures, outputs = _ensure_session_dirs("new_session")

    assert captures.is_dir()
    assert outputs.is_dir()


def test_ensure_session_dirs_existing_nonempty_raises_and_preserves_content(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    existing = tmp_path / "captures" / "dup_session"
    existing.mkdir(parents=True)
    marker = existing / "000000.png"
    marker.write_bytes(b"dummy")

    with pytest.raises(RuntimeError):
        _ensure_session_dirs("dup_session")

    assert marker.read_bytes() == b"dummy"     # 中身が1バイトも変化していない
    assert list(existing.iterdir()) == [marker]


@pytest.mark.parametrize("bad_session", ["..", "a/b", "a\\b", ""])
def test_ensure_session_dirs_rejects_unsafe_name(bad_session, tmp_path, monkeypatch):
    """`..`・区切り文字混入・空文字は単一ディレクトリ名でないため raise。"""
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")

    with pytest.raises(ValueError):
        _ensure_session_dirs(bad_session)


def test_ensure_session_dirs_rejects_absolute_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")

    with pytest.raises(ValueError):
        _ensure_session_dirs(str(tmp_path))


def test_ensure_session_dirs_normal_name_still_succeeds(tmp_path, monkeypatch):
    """単一ディレクトリ名ガード追加後も、通常名では従来どおり成功すること。"""
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")

    captures, outputs = _ensure_session_dirs("ok_session")

    assert captures.is_dir()
    assert outputs.is_dir()


def test_ensure_session_dirs_existing_empty_dir_is_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    (tmp_path / "captures" / "empty_session").mkdir(parents=True)
    (tmp_path / "outputs" / "empty_session").mkdir(parents=True)

    captures, outputs = _ensure_session_dirs("empty_session")

    assert captures.is_dir()
    assert outputs.is_dir()


# ===== セッション動画: _LatestFrameSlot =====

def test_latest_frame_slot_starts_empty_and_returns_updated_reference():
    slot = _LatestFrameSlot()
    assert slot.latest() is None

    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    slot.update(frame)

    assert slot.latest() is frame


# ===== セッション動画: _session_video_paths =====

def test_session_video_paths_uses_config_names(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSION_VIDEO_RAW_NAME", "custom_raw.mp4")
    monkeypatch.setattr(config, "SESSION_VIDEO_DEPTH_NAME", "custom_depth.mp4")
    captures_dir = tmp_path / "captures" / "s"
    outputs_dir = tmp_path / "outputs" / "s"

    raw_path, depth_path = _session_video_paths(captures_dir, outputs_dir)

    assert raw_path == captures_dir / "custom_raw.mp4"
    assert depth_path == outputs_dir / "custom_depth.mp4"


# ===== セッション動画: フェイク VideoWriter によるテストダブル =====

class _FakeVideoWriter:
    """cv2.VideoWriter の最小フェイク。実コーデック・実ファイル I/O 無しでテストする。"""

    def __init__(self, opened: bool = True, write_ok: bool = True):
        self._opened = opened
        self.write_ok = write_ok
        self.written: list[np.ndarray] = []
        self.released = 0

    def isOpened(self) -> bool:
        return self._opened

    def write(self, frame: np.ndarray) -> bool:
        if self.write_ok:
            self.written.append(frame)
        return self.write_ok

    def release(self) -> None:
        self.released += 1


def _fake_writer_factory(writers):
    """あらかじめ用意した fake writer 群を、呼び出し順に1つずつ返す factory。"""
    it = iter(writers)

    def factory(_path, _fourcc, _fps, _frame_size):
        return next(it)

    return factory


class _StubGrabber:
    """_FrameGrabber の latest()/stopped だけを模した最小スタブ。"""

    def __init__(self, raw: np.ndarray | None, frame_id: int = 0, stopped: bool = False):
        self._raw = raw
        self._frame_id = frame_id
        self.stopped = stopped

    def latest(self):
        return self._raw, self._frame_id


def _make_recorder(tmp_path, *, raw_writer=None, depth_writer=None, fps=30.0,
                    frame_size=config.IMAGE_SIZE) -> _SessionVideoRecorder:
    raw_writer = raw_writer if raw_writer is not None else _FakeVideoWriter()
    depth_writer = depth_writer if depth_writer is not None else _FakeVideoWriter()
    return _SessionVideoRecorder(
        tmp_path / "video_raw.mp4", tmp_path / "video_depth.mp4", _LatestFrameSlot(),
        fps=fps, fourcc="mp4v", frame_size=frame_size,
        writer_factory=_fake_writer_factory([raw_writer, depth_writer]))


# ===== セッション動画: _open_video_writer =====

def test_open_video_writer_raises_and_releases_when_not_opened(tmp_path):
    fake = _FakeVideoWriter(opened=False)

    with pytest.raises(RuntimeError):
        _open_video_writer(tmp_path / "x.mp4", fps=30.0, fourcc="mp4v", frame_size=config.IMAGE_SIZE,
                            writer_factory=lambda *a, **k: fake)

    assert fake.released == 1


# ===== セッション動画: _SessionVideoRecorder =====

def test_session_video_recorder_init_rejects_nonpositive_fps(tmp_path):
    with pytest.raises(ValueError):
        _make_recorder(tmp_path, fps=0.0)


def test_session_video_recorder_init_releases_first_writer_if_second_fails(tmp_path):
    good = _FakeVideoWriter(opened=True)
    bad = _FakeVideoWriter(opened=False)

    with pytest.raises(RuntimeError):
        _make_recorder(tmp_path, raw_writer=good, depth_writer=bad)

    assert good.released == 1


def test_start_rejects_grabber_without_required_interface(tmp_path):
    rec = _make_recorder(tmp_path)
    with pytest.raises(ValueError):
        rec.start(object())


def test_write_one_tick_skips_both_when_no_raw_frame(tmp_path):
    raw_w, depth_w = _FakeVideoWriter(), _FakeVideoWriter()
    rec = _make_recorder(tmp_path, raw_writer=raw_w, depth_writer=depth_w)
    rec._grabber = _StubGrabber(raw=None)

    rec._write_one_tick()

    assert raw_w.written == []
    assert depth_w.written == []


def test_write_one_tick_writes_preprocessed_raw_and_black_when_slot_empty(tmp_path):
    raw_w, depth_w = _FakeVideoWriter(), _FakeVideoWriter()
    rec = _make_recorder(tmp_path, raw_writer=raw_w, depth_writer=depth_w)
    raw = np.zeros((*reversed(config.WEBCAM_NATIVE_SIZE), 3), dtype=np.uint8)
    rec._grabber = _StubGrabber(raw=raw)

    rec._write_one_tick()

    assert len(raw_w.written) == 1
    assert raw_w.written[0].shape == (config.IMAGE_SIZE[1], config.IMAGE_SIZE[0], 3)  # preprocess 後の形状
    assert len(depth_w.written) == 1
    np.testing.assert_array_equal(
        depth_w.written[0], np.zeros((config.IMAGE_SIZE[1], config.IMAGE_SIZE[0], 3), dtype=np.uint8))


def test_write_one_tick_sample_and_holds_latest_display_frame(tmp_path):
    raw_w, depth_w = _FakeVideoWriter(), _FakeVideoWriter()
    slot = _LatestFrameSlot()
    rec = _SessionVideoRecorder(
        tmp_path / "video_raw.mp4", tmp_path / "video_depth.mp4", slot,
        fps=30.0, fourcc="mp4v", frame_size=config.IMAGE_SIZE,
        writer_factory=_fake_writer_factory([raw_w, depth_w]))
    raw = np.zeros((*reversed(config.WEBCAM_NATIVE_SIZE), 3), dtype=np.uint8)
    rec._grabber = _StubGrabber(raw=raw)
    color = np.full((config.IMAGE_SIZE[1], config.IMAGE_SIZE[0], 3), 7, dtype=np.uint8)
    slot.update(color)

    rec._write_one_tick()
    rec._write_one_tick()

    assert len(depth_w.written) == 2
    assert depth_w.written[0] is color        # サンプル&ホールド: 新しい絵が来るまで同一参照を繰り返す
    assert depth_w.written[1] is color


def test_write_one_tick_raises_when_writer_write_fails(tmp_path):
    raw_w = _FakeVideoWriter(write_ok=False)
    rec = _make_recorder(tmp_path, raw_writer=raw_w)
    raw = np.zeros((*reversed(config.WEBCAM_NATIVE_SIZE), 3), dtype=np.uint8)
    rec._grabber = _StubGrabber(raw=raw)

    with pytest.raises(RuntimeError):
        rec._write_one_tick()


def test_raise_if_error_and_log_error_if_any(tmp_path):
    rec = _make_recorder(tmp_path)
    rec._error = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        rec.raise_if_error()

    rec.log_error_if_any()   # raise せず記録のみ（例外にならないことを確認）


def test_ensure_released_is_idempotent(tmp_path):
    raw_w, depth_w = _FakeVideoWriter(), _FakeVideoWriter()
    rec = _make_recorder(tmp_path, raw_writer=raw_w, depth_writer=depth_w)

    rec.ensure_released()
    rec.ensure_released()

    assert raw_w.released == 1
    assert depth_w.released == 1


def test_start_and_stop_and_join_releases_writers(tmp_path):
    raw_w, depth_w = _FakeVideoWriter(), _FakeVideoWriter()
    rec = _make_recorder(tmp_path, raw_writer=raw_w, depth_writer=depth_w, fps=1000.0)
    grabber = _StubGrabber(raw=None, stopped=False)

    rec.start(grabber)
    rec.stop_and_join(timeout=1.0)

    assert raw_w.released == 1
    assert depth_w.released == 1


# ===== セッション動画: _write_session_meta の session_video キー =====

def _dummy_params() -> DepthParams:
    return DepthParams(v_pos=1.0, u_pos=1.0, a_pos=1.0, w_pos=0.0,
                       v_neg=1.0, u_neg=1.0, a_neg=1.0, w_neg=0.0)


def test_write_session_meta_records_session_video_disabled_by_default(tmp_path):
    _write_session_meta(tmp_path, _dummy_params(), None, StillImageSource(tmp_path / "x.png"))

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["session_video"] == {"enabled": False}


def test_write_session_meta_records_session_video_enabled_details(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSION_VIDEO_FPS", 15.0)
    monkeypatch.setattr(config, "SESSION_VIDEO_FOURCC", "mp4v")
    monkeypatch.setattr(config, "SESSION_VIDEO_RAW_NAME", "video_raw.mp4")
    monkeypatch.setattr(config, "SESSION_VIDEO_DEPTH_NAME", "video_depth.mp4")

    _write_session_meta(tmp_path, _dummy_params(), None, StillImageSource(tmp_path / "x.png"),
                        record_video=True)

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["session_video"] == {
        "enabled": True, "fps": 15.0, "fourcc": "mp4v",
        "raw": "video_raw.mp4", "depth": "video_depth.mp4",
    }


def test_write_session_meta_records_display_range(tmp_path, monkeypatch):
    """表示レンジ（DEPTH_MIN/DEPTH_MAX）を記録する（viz PNG の色の割り当てを事後に確認できるように）。"""
    monkeypatch.setattr(config, "DEPTH_MIN", 0)
    monkeypatch.setattr(config, "DEPTH_MAX", 5000)

    _write_session_meta(tmp_path, _dummy_params(), None, StillImageSource(tmp_path / "x.png"))

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["display"] == {"DEPTH_MIN": 0, "DEPTH_MAX": 5000}
    assert "DEPTH_MAX" not in meta["config"]     # 計算設定（再現一致の条件）とは分けて持つ


# ===== run: 録画の保存失敗（書込み失敗を握りつぶさず異常として扱う） =====

class _OneFrameSource(FrameSource):
    """raw を 1 枚だけ返して EOF になる最小 source（実カメラ・実ファイル無し）。"""

    def __init__(self):
        self._n = 0

    def open(self) -> None:
        pass

    def read(self):
        if self._n >= 1:
            return False, None
        self._n += 1
        return True, np.zeros((*reversed(config.WEBCAM_NATIVE_SIZE), 3), dtype=np.uint8)

    def release(self) -> None:
        pass


def _run_one_frame(tmp_path, monkeypatch, fail_when=None):
    """GUI だけ無害化して run を 1 フレーム回す。fail_when(path) が真の書込みだけ imwrite が False を返す。"""
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
    real_imwrite = cv2.imwrite

    def imwrite(path, img, *args):
        if fail_when is not None and fail_when(str(path)):
            return False                                # OpenCV は書込み失敗を例外でなく False で返す
        return real_imwrite(path, img, *args)

    monkeypatch.setattr(cv2, "imwrite", imwrite)
    run(_OneFrameSource(), _dummy_params(), record=True, save_viz=True, session="s", log_every=0)
    return tmp_path / "captures" / "s", tmp_path / "outputs" / "s"


class _LockstepSource(FrameSource):
    """raw を n 枚返す source。直前の 1 枚の処理が終わるまで次を返さない（取りこぼしなしで全フレームを処理させる）。"""

    def __init__(self, n):
        self.total = n
        self.n = 0
        self.consumed = threading.Event()
        self.consumed.set()

    def open(self) -> None:
        pass

    def read(self):
        if not self.consumed.wait(timeout=10):
            return False, None
        self.consumed.clear()
        if self.n >= self.total:
            return False, None
        self.n += 1
        return True, np.zeros((*reversed(config.WEBCAM_NATIVE_SIZE), 3), dtype=np.uint8)

    def release(self) -> None:
        pass


def test_run_live_view_holds_valid_pixels_but_saves_clean_outputs(tmp_path, monkeypatch):
    """ライブ表示だけが valid-hold・並置・キー切替の影響を受け、保存する npy・viz は影響を受けない。

    フレーム 0 でだけ有効な画素 (100,100) が、hold ON のフレーム 1 の表示には残り、v キーで OFF にした
    フレーム 2 の表示では黒に戻る。保存する viz はどのフレームでもその画素が黒（クリーン版）である。
    """
    import realtime.runner as runner_mod

    n_frames = 4
    src = _LockstepSource(n_frames)
    depths = []
    for k in range(n_frames):
        d = np.full((_H, _W), np.nan, dtype=np.float32)
        d[50, 50] = 3000.0                       # 全フレームで有効
        if k == 0:
            d[100, 100] = 2000.0                 # フレーム 0 でだけ有効
        depths.append(d)
    counter = {"i": 0}

    def fake_process_frame(proc, params):
        d = depths[counter["i"]]
        counter["i"] += 1
        src.consumed.set()                       # 次のフレームを返してよい
        return d

    shown = []
    keys = iter([-1, ord("v"), -1, -1])          # 2 回目の waitKey（フレーム 1 の表示後）で hold を OFF にする
    monkeypatch.setattr(runner_mod, "process_frame", fake_process_frame)
    monkeypatch.setattr(config, "CAPTURES_DIR", tmp_path / "captures")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: next(keys, -1))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)

    run(src, _dummy_params(), record=True, save_viz=True, session="live", log_every=0)

    assert len(shown) == n_frames
    assert all(img.shape == (_H, 2 * _W, 3) for img in shown)         # 左: 入力画像、右: 距離マップ
    black = (0, 0, 0)
    px = [tuple(int(c) for c in img[100, _W + 100]) for img in shown]
    assert px[0] != black                         # フレーム 0: 有効画素そのもの
    assert px[1] != black                         # フレーム 1: hold ON なので直前の有効値が残る
    assert px[2] == black                         # フレーム 2: v キーで hold OFF
    assert px[3] == black
    outputs = tmp_path / "outputs" / "live"
    for k in range(n_frames):
        saved = np.load(str(outputs / f"{k:06d}.npy"))
        np.testing.assert_array_equal(saved, depths[k])               # 保存する depth は process_frame の出力のまま
        viz = cv2.imread(str(outputs / f"{k:06d}_viz.png"))
        assert viz.shape == (_H, _W, 3)                               # 保存 viz は距離マップだけ（並置しない）
        if k > 0:
            assert tuple(int(c) for c in viz[100, 100]) == black      # 保存 viz には valid-hold を掛けない


def test_run_saves_raw_png_depth_npy_and_viz(tmp_path, monkeypatch):
    captures, outputs = _run_one_frame(tmp_path, monkeypatch)

    assert (captures / "000000.png").is_file()
    assert (outputs / "000000_viz.png").is_file()
    assert np.load(str(outputs / "000000.npy")).dtype == np.float32


def test_run_raises_without_saving_npy_when_raw_png_write_fails(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="raw PNG"):
        _run_one_frame(tmp_path, monkeypatch, fail_when=lambda p: p.startswith(str(tmp_path / "captures")))

    assert list((tmp_path / "outputs" / "s").glob("*.npy")) == []   # raw の欠けた npy を残さない


def test_run_raises_when_viz_write_fails(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="viz PNG"):
        _run_one_frame(tmp_path, monkeypatch, fail_when=lambda p: p.endswith("_viz.png"))

    assert (tmp_path / "captures" / "s" / "000000.png").is_file()   # canonical な raw と npy は保存済み
    assert (tmp_path / "outputs" / "s" / "000000.npy").is_file()
