import paddle
import paddle.nn.functional as F
import paddle.nn as nn

epsilon = 1e-5
smooth = 1


def dsc(y_true, y_pred):
    smooth = 1.
    y_true_f = paddle.flatten(y_true)
    y_pred_f = paddle.flatten(y_pred)
    intersection = paddle.sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / \
            (paddle.sum(y_true_f) + paddle.sum(y_pred_f) + smooth)
    return score


def dice_loss(y_true, y_pred):
    loss = 1 - dsc(y_true, y_pred)
    return loss


def bce_dice_loss(y_true, y_pred):
    loss = F.binary_cross_entropy(y_pred, y_true) + dice_loss(y_true, y_pred)
    return loss


def confusion(y_true, y_pred):
    smooth = 1
    y_pred_pos = paddle.clip(y_pred, 0, 1)
    y_pred_neg = 1 - y_pred_pos
    y_pos = paddle.clip(y_true, 0, 1)
    y_neg = 1 - y_pos

    tp = paddle.sum(y_pos * y_pred_pos)
    fp = paddle.sum(y_neg * y_pred_pos)
    fn = paddle.sum(y_pos * y_pred_neg)

    prec = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    return prec, recall


def tp(y_true, y_pred):
    smooth = 1
    y_pred_pos = paddle.round(paddle.clip(y_pred, 0, 1))
    y_pos = paddle.round(paddle.clip(y_true, 0, 1))
    tp = (paddle.sum(y_pos * y_pred_pos) + smooth) / \
         (paddle.sum(y_pos) + smooth)
    return tp


def tn(y_true, y_pred):
    smooth = 1
    y_pred_pos = paddle.round(paddle.clip(y_pred, 0, 1))
    y_pred_neg = 1 - y_pred_pos
    y_pos = paddle.round(paddle.clip(y_true, 0, 1))
    y_neg = 1 - y_pos

    tn = (paddle.sum(y_neg * y_pred_neg) + smooth) / \
         (paddle.sum(y_neg) + smooth)
    return tn


def tversky(y_true, y_pred):
    y_true_pos = paddle.flatten(y_true)
    y_pred_pos = paddle.flatten(y_pred)

    true_pos = paddle.sum(y_true_pos * y_pred_pos)
    false_neg = paddle.sum(y_true_pos * (1 - y_pred_pos))
    false_pos = paddle.sum((1 - y_true_pos) * y_pred_pos)

    alpha = 0.7
    return (true_pos + smooth) / \
           (true_pos + alpha * false_neg + (1 - alpha) * false_pos + smooth)


def tversky_loss(y_true, y_pred):
    return 1 - tversky(y_true, y_pred)


def focal_tversky(y_true, y_pred):
    pt_1 = tversky(y_true, y_pred)
    gamma = 0.75
    return paddle.pow((1 - pt_1), gamma)


class FocalTverskyLoss(nn.Layer):
    def __init__(self):
        super(FocalTverskyLoss, self).__init__()

    def forward(self, inputs, targets):
        # Convert mask logits to probabilities before focal Tversky loss.
        inputs = F.sigmoid(inputs)
        return focal_tversky(targets, inputs)
