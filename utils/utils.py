import numpy as np
import cv2
import matplotlib.pyplot as plt



def bbox_clip_xyxy(xyxy, width, height):
    """Clip bounding box with format (xmin, ymin, xmax, ymax) to specified boundary.

    All bounding boxes will be clipped to the new region `(0, 0, width, height)`.

    Parameters
    ----------
    xyxy : list, tuple or numpy.ndarray
        The bbox in format (xmin, ymin, xmax, ymax).
        If numpy.ndarray is provided, we expect multiple bounding boxes with
        shape `(N, 4)`.
    width : int or float
        Boundary width.
    height : int or float
        Boundary height.

    Returns
    -------
    type
        Description of returned object.

    """
    if isinstance(xyxy, (tuple, list)):
        if not len(xyxy) == 4:
            raise IndexError(
                "Bounding boxes must have 4 elements, given {}".format(len(xyxy)))
        x1 = np.minimum(width - 1, np.maximum(0, xyxy[0]))
        y1 = np.minimum(height - 1, np.maximum(0, xyxy[1]))
        x2 = np.minimum(width - 1, np.maximum(0, xyxy[2]))
        y2 = np.minimum(height - 1, np.maximum(0, xyxy[3]))
        return (x1, y1, x2, y2)
    elif isinstance(xyxy, np.ndarray):
        if not xyxy.size % 4 == 0:
            raise IndexError(
                "Bounding boxes must have n * 4 elements, given {}".format(xyxy.shape))
        x1 = np.minimum(width - 1, np.maximum(0, xyxy[:, 0]))
        y1 = np.minimum(height - 1, np.maximum(0, xyxy[:, 1]))
        x2 = np.minimum(width - 1, np.maximum(0, xyxy[:, 2]))
        y2 = np.minimum(height - 1, np.maximum(0, xyxy[:, 3]))
        return np.hstack((x1, y1, x2, y2))
    else:
        raise TypeError(
            'Expect input xywh a list, tuple or numpy.ndarray, given {}'.format(type(xyxy)))
        

def bbox_xywh_to_xyxy(xywh):
    """Convert bounding boxes from format (x, y, w, h) to (xmin, ymin, xmax, ymax)

    Parameters
    ----------
    xywh : list, tuple or numpy.ndarray
        The bbox in format (x, y, w, h).
        If numpy.ndarray is provided, we expect multiple bounding boxes with
        shape `(N, 4)`.

    Returns
    -------
    tuple or numpy.ndarray
        The converted bboxes in format (xmin, ymin, xmax, ymax).
        If input is numpy.ndarray, return is numpy.ndarray correspondingly.

    """
    if isinstance(xywh, (tuple, list)):
        if not len(xywh) == 4:
            raise IndexError(
                "Bounding boxes must have 4 elements, given {}".format(len(xywh)))
        w, h = np.maximum(xywh[2] - 1, 0), np.maximum(xywh[3] - 1, 0)
        return (xywh[0], xywh[1], xywh[0] + w, xywh[1] + h)
    elif isinstance(xywh, np.ndarray):
        if not xywh.size % 4 == 0:
            raise IndexError(
                "Bounding boxes must have n * 4 elements, given {}".format(xywh.shape))
        xyxy = np.hstack((xywh[:, :2], xywh[:, :2] + np.maximum(0, xywh[:, 2:4] - 1)))
        return xyxy
    else:
        raise TypeError(
            'Expect input xywh a list, tuple or numpy.ndarray, given {}'.format(type(xywh)))




''' Visualize 2d/3D keypoints of one person '''
skeleton_18 = ((1, 0), (2, 1), (3, 2),  # 2
                (4, 0), (5, 4), (6, 5),  # 5
                (7, 0), (17, 7),  # 7
                (9, 8), (10, 9),  # 9
                (11, 8), (12, 11), (13, 12),  # 12
                (14, 8), (15, 14), (16, 15),  # 15
                (17, 8))  # 16


# Visualize 3D keypoints of one person
def Vis_keypoints_3d(ax1, preds_3d, img_shape, axis_lim = None, skeleton = skeleton_18, s = 100, lw = 7):
    height, width = img_shape[0], img_shape[1] # -z and x axis
    preds_3d = np.array(preds_3d)
    
    # Set limits
    if axis_lim is None:
        ax1.set_xlim3d([np.min(preds_3d[:,0])*0.7, width*0.3 + 0.7*np.max(preds_3d[:,0])])
        ax1.set_zlim3d([0, (np.max(preds_3d[:,1])-np.min(preds_3d[:,1])) * height / (height - np.min(preds_3d[:,1]))])
        ax1.set_ylim3d([-0.25, 0.5])
    else:
        ax1.set_xlim3d(axis_lim[0])
        ax1.set_zlim3d(axis_lim[1])
        ax1.set_ylim3d(axis_lim[2])
    z_scale = ax1.get_zlim()[0]
    # Draw 3D keypoints
    pred = preds_3d
    cmap = plt.get_cmap('rainbow')
    colors = [cmap(i) for i in np.linspace(0, 1, len(skeleton) + 2)]
    colors = [np.array((c[2], c[1], c[0])) for c in colors]
    
    for si, ske in enumerate(skeleton):
        xd, yd, zd = np.zeros(2), np.zeros(2), np.zeros(2)
        xd[0], yd[0], zd[0] = pred[ske[0], 0], pred[ske[0], 2], np.max(pred[:,1]) - pred[ske[0], 1] - z_scale
        xd[1], yd[1], zd[1] = pred[ske[1], 0], pred[ske[1], 2], np.max(pred[:,1]) - pred[ske[1], 1] - z_scale
        ax1.scatter3D(xd,yd,zd, color=colors[si], marker='o', s=s)
        ax1.plot3D(xd, yd, zd, color=colors[si], linewidth=lw)
    ax1.view_init(elev=20, azim=-80)
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])
    ax1.set_zticklabels([])
    
    return ax1




# Draw 2D keypoints
def Vis_keypoints_2d(img, kps, kps_lines = skeleton_18, kp_thresh=0.4, alpha=1, r = 6, lw = 6):

    # Convert from plt 0-1 RGBA colors to 0-255 BGR colors for opencv.
    cmap = plt.get_cmap('rainbow')
    colors = [cmap(i) for i in np.linspace(0, 1, len(kps_lines) + 2)]
    colors = [(c[2] * 255, c[1] * 255, c[0] * 255) for c in colors]

    # Perform the drawing on a copy of the image, to allow for blending.
    kp_mask = img.copy()

    # Draw the keypoints.
    for link in range(len(kps_lines)):
        i1 = kps_lines[link][0]
        i2 = kps_lines[link][1]
        p1 = kps[i1, 0].astype(np.int32), kps[i1, 1].astype(np.int32)
        p2 = kps[i2, 0].astype(np.int32), kps[i2, 1].astype(np.int32)
        if kps[i1, 2] > kp_thresh and kps[i2, 2] > kp_thresh:
            cv2.line(
                kp_mask, p1, p2,
                color=colors[link], thickness=lw, lineType=cv2.LINE_AA)
        if kps[i1, 2] > kp_thresh:
            cv2.circle(
                kp_mask, p1,
                radius=r, color=colors[link], thickness=-1, lineType=cv2.LINE_AA)
        if kps[i2, 2] > kp_thresh:
            cv2.circle(
                kp_mask, p2,
                radius=r, color=colors[link], thickness=-1, lineType=cv2.LINE_AA)

    # Blend the keypoints.
    return cv2.addWeighted(img, 1.0 - alpha, kp_mask, alpha, 0)