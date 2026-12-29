"""Inputs that make the models independent of font conventions, and the synthetic font styles."""
import numpy as np
import torch
from glyph_fixtures import plus

from strokegen.data import collate
from strokegen.decode import assemble_strokes
from strokegen.features import B_OPPOSITE, cut_to_original, glyph_features, winding_sign
from strokegen.model import CutModel, OrderNet
from strokegen.order import N_OPROBE, N_PFEAT, N_SFEAT, ORDER_IMG, order_inputs, stroke_record
from strokegen.raster import iou, render, render_union
from strokegen.svg_io import parse_path
from strokegen.synth import random_style, synth_glyph, synth_record

# 口-like: an outer square and its counter, plus a separate bar
BOX = ("M 100 100 L 900 100 L 900 900 L 100 900 Z M 250 250 L 250 750 L 750 750 L 750 250 Z "
       "M 100 -50 L 900 -50 L 900 0 L 100 0 Z")


def _reversed(contours):
    return [[s.reversed() for s in c[::-1]] for c in contours]


def _maps(contours):
    """seg: index of each segment in the reversed glyph; cut: the reversed glyph's 'cut after' index for the
    boundary after each segment."""
    seg, cut, off = [], [], 0
    for c in contours:
        n = len(c)
        seg += [off + n - 1 - k for k in range(n)]
        cut += [off + (n - 2 - k) % n for k in range(n)]
        off += n
    return np.array(seg), np.array(cut)


def test_reversed_outline_gets_the_same_predictions():
    torch.manual_seed(0)
    model = CutModel(d=32, layers=2).eval()
    for g in (plus(), parse_path(BOX)):
        r = _reversed(g)
        assert winding_sign(g) == -winding_sign(r)
        fg, fr = glyph_features(g), glyph_features(r)
        seg, cut = _maps(g)
        assert np.allclose(fg["feat"], fr["feat"][seg], atol=1e-5)
        assert (fg["bucket"] == fr["bucket"][np.ix_(seg, seg)]).all()
        with torch.no_grad():
            og = model(collate([dict(fg, index=0)]))
            orr = model(collate([dict(fr, index=0)]))
        cg = cut_to_original(og["cut"][0].numpy(), fg)
        cr = cut_to_original(orr["cut"][0].numpy(), fr)
        assert np.allclose(cg, cr[cut], atol=1e-5)
        assert np.allclose(og["aff"][0].numpy(), orr["aff"][0].numpy()[np.ix_(seg, seg)], atol=1e-5)


def test_cut_outputs_follow_the_outline_order():
    """cut_to_original makes token cuts 'cut after segment k' of the given outline, in either winding."""
    for g in (plus(), _reversed(plus())):
        f = glyph_features(g)
        n = len(f["nxt"])
        flat_next = np.concatenate([np.roll(np.arange(n), -1)])  # one contour
        # a fake model that cuts exactly where token i and its nxt differ in a labelling
        lab = np.arange(n) // 3
        token_cut = (lab != lab[f["nxt"]]).astype(float)
        assert (cut_to_original(token_cut, f) == (lab != lab[flat_next])).all()


def test_counter_sides_are_marked_as_opposite():
    f = glyph_features(parse_path(BOX))
    # the outer square's left edge (segment 3: 100,900 -> 100,100) faces the counter's left edge (segment 4)
    assert f["bucket"][3, 4] == B_OPPOSITE and f["bucket"][4, 3] == B_OPPOSITE


def test_synthetic_glyph_labels_every_stroke_and_covers_the_union():
    medians = [np.array([[150, 450], [850, 450]]), np.array([[500, 750], [500, 100]])]  # 十
    rng = np.random.default_rng(0)
    for _ in range(10):
        style = random_style(rng)
        g = synth_glyph(medians, style, rng)
        assert g is not None
        contours, lab, loops, meds = g
        assert set(lab[lab >= 0].tolist()) == {0, 1} and (lab >= 0).mean() > 0.9
        strokes = assemble_strokes(contours, np.where(lab >= 0, lab, 0))
        assert iou(render_union(strokes), render(contours)) > 0.97
        assert iou(render_union(loops), render(contours)) > 0.99
        assert len(meds) == 2


def test_synthetic_records_are_deterministic():
    rec = dict(char="十", medians=[np.array([[150, 450], [850, 450]]), np.array([[500, 750], [500, 100]])])
    a, b = synth_record(rec, 7), synth_record(rec, 7)
    assert (a["seg_stroke"] == b["seg_stroke"]).all() and a["hash"] == b["hash"]
    assert len(a["strokes_gt"]) == len(a["medians"]) == 2


def test_order_net_takes_the_glyph_raster():
    contours = plus()
    lab = np.array([1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1])
    records = [stroke_record(loops) for loops in assemble_strokes(contours, lab)]
    oin = order_inputs(records, contours)
    assert oin["x"].shape == (2, N_SFEAT) and oin["pair"].shape == (2, 2, N_PFEAT)
    assert oin["img"].shape == (1, ORDER_IMG, ORDER_IMG) and oin["img"].dtype == np.uint8
    assert oin["probe"].shape == (2, N_OPROBE, 2) and np.abs(oin["probe"]).max() <= 1.0
    net = OrderNet(d=32, layers=1).eval()
    with torch.no_grad():
        out = net(torch.from_numpy(oin["x"])[None], torch.zeros(1, 2, dtype=torch.bool),
                  torch.from_numpy(oin["pair"])[None], torch.from_numpy(oin["img"])[None].float() / 255,
                  torch.from_numpy(oin["probe"])[None])
    assert out["dir"].shape == (1, 2) and out["prec"].shape == (1, 2, 2)
    assert torch.allclose(out["prec"], -out["prec"].transpose(1, 2))


def test_snapped_junction_is_flush_and_exactly_labelled():
    # ⌐: a bar that stops 60 units short of a post's centre line (within reach: the larger pen width, 80);
    # snapping moves its end onto the post's centre line or far edge
    medians = [np.array([[200, 600], [500, 600]]), np.array([[560, 800], [560, 200]])]
    style = dict(width=80.0, contrast=0.0, cap="flat", join="mitre", smooth=0, jitter=0.0, simplify=0.5, snap=1.0)
    ends = set()
    for seed in range(8):
        g = synth_glyph(medians, style, np.random.default_rng(seed))
        assert g is not None
        contours, lab, loops, meds = g
        ends.add(int(meds[0][-1][0]))
        assert set(lab[lab >= 0].tolist()) == {0, 1}
        assert iou(render_union(loops), render(contours)) > 0.99
        assert len(contours) == 1  # the bar now touches the post
    assert ends == {560, 600}  # centre line and far edge


def test_clean_sans_synthetic_preserves_labels_and_merges_collinear():
    medians = [
        np.array([[150, 700], [500, 702], [850, 700]]),
        np.array([[500, 700], [502, 400], [500, 100]]),
    ]
    rng = np.random.default_rng(3)
    saw_clean = False
    for _ in range(12):
        style = random_style(rng, snap=True, clean_sans=True)
        g = synth_glyph(medians, style, rng)
        assert g is not None
        contours, lab, loops, _ = g
        assert set(lab[lab >= 0].tolist()) == {0, 1}
        assert iou(render_union(loops), render(contours)) > 0.97
        if style.get("merge_collinear", 0) > 0:
            saw_clean = True
            assert sum(len(c) for c in contours) <= 24
    assert saw_clean
