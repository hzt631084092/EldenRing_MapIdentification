# 这个文件仅作参考。不用阅读，也不用修改。

import cv2, numpy as np, math

# ---------- A) 外框粗定位（CLAHE + Canny + HoughP + 双峰验证 + 聚类） ----------
def detect_outer_rect(roi):
    h,w = roi.shape[:2]
    # 轻微对比增强（仅 L 通道）
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L,A,B = cv2.split(lab)
    L2 = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8,8)).apply(L)
    enh = cv2.cvtColor(cv2.merge([L2,A,B]), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    # 候选线约束带（避开顶部黑条、底部提示条、最左右边缘）
    top_cut, bot_cut   = int(0.10*h), int(0.90*h)
    left_cut, right_cut = int(0.03*w), int(0.97*w)

    # 梯度用于“双峰”验证
    sobx = cv2.Sobel(gray, cv2.CV_32F, 1,0,3)
    soby = cv2.Sobel(gray, cv2.CV_32F, 0,1,3)
    mag  = np.hypot(sobx, soby)

    # 边缘 & 霍夫
    edges = cv2.Canny(gray, 80, 180, apertureSize=3, L2gradient=True)
    min_h_len, min_v_len = int(0.30*w), int(0.30*h)           # 长线约束
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                            minLineLength=min(min_h_len, min_v_len),
                            maxLineGap=12)

    def angle_ok(x1,y1,x2,y2,tol=1.5):
        ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
        ang = ang if ang <= 90 else 180 - ang
        return (ang <= tol, ang >= 90-tol)

    def two_peak_valid(profile, min_sep=18, max_sep=60, thresh_ratio=0.50):
        p = np.asarray(profile, np.float32)
        if p.size < max_sep + 5: return False
        p = cv2.GaussianBlur(p.reshape(-1,1),(1,5),0).ravel()
        T = np.percentile(p, 85) * thresh_ratio
        peaks = [i for i in range(1,len(p)-1) if p[i]>p[i-1] and p[i]>p[i+1] and p[i]>T]
        return any(18 <= abs(peaks[j]-peaks[i]) <= 60 for i in range(len(peaks)) for j in range(i+1,len(peaks)))

    cand, Hs, Vs = [], [], []
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0,:]:
            xm,ym = (x1+x2)//2, (y1+y2)//2
            if not (left_cut<=xm<=right_cut and top_cut<=ym<=bot_cut): 
                continue
            cand.append((x1,y1,x2,y2))
            is_h, is_v = angle_ok(x1,y1,x2,y2, tol=1.5)
            if is_h:
                y = int(round((y1+y2)/2))
                xs = np.linspace(min(x1,x2)+20, max(x1,x2)-20, 21).astype(int)
                cols = [mag[max(0,y-40):min(h,y+40), x] for x in xs if 0<=x<w]
                if len(cols)>=2 and two_peak_valid(np.mean(np.stack(cols,1),1)):
                    Hs.append((x1,y1,x2,y2))
            elif is_v:
                x = int(round((x1+x2)/2))
                ys = np.linspace(min(y1,y2)+20, max(y1,y2)-20, 21).astype(int)
                rows = [mag[y, max(0,x-40):min(w,x+40)] for y in ys if 0<=y<h]
                if len(rows)>=2 and two_peak_valid(np.mean(np.stack(rows,0),0)):
                    Vs.append((x1,y1,x2,y2))

    # 中线聚类取上下/左右两条
    def cluster_mid(lines, axis='h', bin_size=12):
        if not lines: return []
        pos=[(((l[1]+l[3])/2.0) if axis=='h' else ((l[0]+l[2])/2.0), l) for l in lines]
        pos.sort(key=lambda t:t[0])
        clusters=[]
        for p,L in pos:
            if not clusters or abs(p-clusters[-1][0]) > bin_size*1.2:
                clusters.append([p,[L]])
            else:
                cpos,lst=clusters[-1]
                clusters[-1][0]=(cpos*len(lst)+p)/(len(lst)+1); lst.append(L)
        clusters.sort(key=lambda c: len(c[1]), reverse=True)
        return clusters

    hc, vc = cluster_mid(Hs,'h',12), cluster_mid(Vs,'v',12)

    if len(hc)>=2 and len(vc)>=2:
        y_top = int(round(min(hc[0][0], hc[1][0])))
        y_bot = int(round(max(hc[0][0], hc[1][0])))
        x_lft = int(round(min(vc[0][0], vc[1][0])))
        x_rgt = int(round(max(vc[0][0], vc[1][0])))
        ratio = (x_rgt-x_lft)/max(1,(y_bot-y_top))
        if 0.92 <= ratio <= 1.08:
            return [x_lft, y_top, x_rgt, y_bot], cand, Hs, Vs
    return None, cand, Hs, Vs

# 需要更“松”的场景（第二张图）可用这个替代：bot_cut=0.94，minLen=0.25×
def detect_outer_rect_relaxed(roi):
    # 同上，只把 bot_cut 改为 int(0.94*h)，minLineLength 改为 0.25×
    # ……（为简洁此处省略与 detect_outer_rect 相同的公共部分）
    pass

# ---------- B) 颜色+梯度吸附到白色细框（带 corner trim 与位移上限） ----------
def snap_to_white_rgb_prior(roi, outer_rect, inset=40, corner_trim=40, max_shift=28):
    h,w = roi.shape[:2]
    B,G,R = cv2.split(roi)

    # RGB“近白”评分：通道都高、通道间差值小
    min_ch = np.minimum(np.minimum(R,G),B).astype(np.float32)/255.0
    spread = (np.maximum(np.maximum(R,G),B) - np.minimum(np.minimum(R,G),B)).astype(np.float32)/255.0
    Wrgb = min_ch - 0.6*spread

    # LAB/HSV 约束 & 微小梯度增强
    L,a,b  = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB))
    chroma = np.hypot(a.astype(np.float32)-128, b.astype(np.float32)-128)
    S      = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:,:,1].astype(np.float32)
    gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    Gmag   = np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0,3), cv2.Sobel(gray,cv2.CV_32F,0,1,3))
    Gmag  /= (np.max(Gmag)+1e-6)

    # 合成白度 + 低频抑制（突出细线）
    W = (0.70*Wrgb + 0.25*(L.astype(np.float32)/255.0) - 0.012*chroma - 0.002*S + 0.003*Gmag)
    W = W - 0.35*cv2.blur(W, (9,9))

    xl,yt,xr,yb = outer_rect
    # 顶/底：统计列时，左右各裁掉 corner_trim；左/右：统计行时，上下各裁掉 corner_trim
    cx1, cx2 = max(xl+10, xl+inset)+corner_trim, min(xr-10, xr-inset)-corner_trim
    ry1, ry2 = max(yt+10, yt+inset)+corner_trim, min(yb-10, yb-inset)-corner_trim

    # 只向内部搜索，并限制最大位移
    dy_top = int(np.argmax(W[yt:yt+inset*2, cx1:cx2].mean(axis=1))); dy_top = min(dy_top, max_shift)
    dy_bot = int(np.argmax(W[yb-inset*2:yb, cx1:cx2].mean(axis=1)[::-1])); dy_bot = min(dy_bot, max_shift)
    dx_lft = int(np.argmax(W[ry1:ry2, xl:xl+inset*2].mean(axis=0)));       dx_lft = min(dx_lft, max_shift)
    dx_rgt = int(np.argmax(W[ry1:ry2, xr-inset*2:xr].mean(axis=0)[::-1])); dx_rgt = min(dx_rgt, max_shift)

    return [xl+dx_lft, yt+dy_top, xr-dx_rgt, yb-dy_bot]


