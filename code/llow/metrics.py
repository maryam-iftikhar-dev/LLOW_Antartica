"""Paper Eqs. (1)-(5). The paper does not say whether F1 is for the water/LLOW
class or macro-averaged, nor which classes enter mIoU. We report all variants:
  acc            Eq. (1) overall accuracy
  f1_pos         Eq. (2) for the positive class (water / LLOW)
  f1_macro       mean F1 over classes
  miou           Eq. (5) mean IoU over all N classes (background included)
  iou_pos        IoU of the positive class only
"""
import numpy as np


def confusion(y_true, y_pred, n_classes, ignore=255):
    m = y_true != ignore
    t = y_true[m].astype(np.int64)
    p = y_pred[m].astype(np.int64)
    bad = (p < 0) | (p >= n_classes)  # a method that abstains (e.g. no data) is counted as wrong
    p[bad] = (t[bad] + 1) % n_classes
    return np.bincount(t * n_classes + p, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def scores(cm, pos=1):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
        iou = tp / (tp + fp + fn)
    present = cm.sum(1) > 0
    # a class that exists but is never correctly predicted scores 0, not "undefined"
    f1 = np.where(present & (tp == 0), 0.0, f1)
    prec = np.where(present & (tp == 0) & np.isnan(prec), 0.0, prec)
    return dict(
        acc=float(tp.sum() / cm.sum()) if cm.sum() else np.nan,
        f1_pos=float(f1[pos]), prec_pos=float(prec[pos]), rec_pos=float(rec[pos]),
        iou_pos=float(iou[pos]),
        f1_macro=float(np.nanmean(f1[present])),
        miou=float(np.nanmean(iou[present])),
        n=int(cm.sum()), n_pos=int(cm[pos].sum()),
    )


def patch_scores(y_true_list, y_pred_list, n_classes, pos=1, ignore=255):
    """Pooled confusion (one score over all pixels) and per-patch mean."""
    cms = [confusion(t, p, n_classes, ignore) for t, p in zip(y_true_list, y_pred_list)]
    pooled = scores(sum(cms), pos)
    per = [scores(c, pos) for c in cms]
    mean = {k: float(np.nanmean([d[k] for d in per])) for k in per[0]} if per else {}
    return pooled, mean, per
