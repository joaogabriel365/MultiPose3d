import numpy as np
import cv2
import torch
import math
import os
import io
import time
import threading
import matplotlib
matplotlib.use('Agg')  # Previne abertura concorrente de GUIs pelas threads
import matplotlib.pyplot as plt
from collections import deque
from PIL import Image
from ultralytics import YOLO

from models.res50_mobilenetv2_rle import Res50_Mobilenetv2_RLE
from utils.transform import ProcessBox, pixel2cam, pre2coord
from utils.REBA import REBA
from utils.utils import Vis_keypoints_2d

# ══════════════════════════════════════════════════════════════
# CONFIGURAÇÕES TÉCNICAS E INDUSTRIAIS
# ══════════════════════════════════════════════════════════════
CAMERA_INDEX            = 1
MODEL_PATH              = "checkpoints/final.pth"
DET_MODEL_PATH          = "checkpoints/yolov8n.pt"
CONFIANCA_YOLO          = 0.3
MIN_KEYPOINT_CONFIDENCE = 0.5
TAMANHO_JANELA          = 20  # Janela expandida para suavização robusta de tendências posturais
TEMPO_PARA_ATENCAO      = 4.5  # Janela de confirmação estendida para evitar falsos positivos
TEMPO_PARA_INAPTO       = 8.0  # Exige persistência real do risco ergonômico
TEMPO_PARA_RECUPERAR    = 1.5  
TEMPO_PARA_RENDER_3D    = 5.0  
COOLDOWN_CAPTURA        = 15.0 
input_size              = [192, 256]
bbox_real               = (2000, 2000)
focal                   = [1500, 1500]

CTX = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
banco_lock = threading.Lock()

J = {
    "quadril_c":  0, "quadril_d":  1, "joelho_d":   2, "tornozelo_d": 3,
    "quadril_e":  4, "joelho_e":   5, "tornozelo_e": 6, "coluna_b":   7,
    "coluna_m":   8, "pescoco":    9, "cabeca": 10, "ombro_d":   11,
    "cotovelo_d": 12, "pulso_d":    13, "ombro_e":   14, "cotovelo_e": 15,
    "pulso_e":    16, "coluna_t":  17,
}

# ══════════════════════════════════════════════════════════════
# FILTRAGEM TEMPORAL AVANÇADA (ONE EURO FILTER)
# ══════════════════════════════════════════════════════════════
class OneEuroFilter:
    def __init__(self, te, min_cutoff=0.6, beta=0.015, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = np.copy(te)
        self.dx_prev = np.zeros_like(te)
        self.last_time = None

    def __call__(self, t, x):
        if self.last_time is None:
            self.last_time = t
            self.x_prev = np.copy(x)
            return x

        dt = t - self.last_time
        if dt <= 0:
            return self.x_prev

        a_d = 1.0 / (1.0 + self.d_cutoff / (2 * math.pi * dt))
        dx = (x - self.x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_s = 1.0 / (1.0 + cutoff / (2 * math.pi * dt))
        x_hat = a_s * x + (1.0 - a_s) * self.x_prev

        self.x_prev = np.copy(x_hat)
        self.dx_prev = np.copy(dx_hat)
        self.last_time = t
        return x_hat

class EstimadorPerspectiva:
    def estimar(self, jts3d):
        quadril = jts3d[J["quadril_c"]]
        pescoco = jts3d[J["pescoco"]]
        coluna_vec = pescoco - quadril
        coluna_norm = np.linalg.norm(coluna_vec[:2])

        if coluna_norm > 1e-6:
            inclinacao_frontal = math.degrees(math.atan2(abs(coluna_vec[2]), coluna_norm))
        else:
            inclinacao_frontal = 0.0

        ombro_d = jts3d[J["ombro_d"]]
        ombro_e = jts3d[J["ombro_e"]]
        vec_ombros = ombro_e - ombro_d
        azim_real = math.degrees(math.atan2(vec_ombros[2], vec_ombros[0]))

        elev = max(5, min(45, 15 + inclinacao_frontal * 0.3))
        azim = azim_real - 90
        return elev, azim

    def estimar_inclinacao_tronco(self, jts3d):
        quadril = jts3d[J["quadril_c"]]
        pescoco = jts3d[J["pescoco"]]
        vec = pescoco - quadril
        proj_horizontal = math.sqrt(vec[0]**2 + vec[2]**2)
        if abs(vec[1]) < 1e-6:
            return 90.0
        return math.degrees(math.atan2(proj_horizontal, abs(vec[1])))

# ══════════════════════════════════════════════════════════════
# REVISÃO BIOMECÂNICA DO MOTOR ERGONÔMICO (MÉTRICAS CONFIGURÁVEIS)
# ══════════════════════════════════════════════════════════════
def calcular_score_ergonomico(coords):
    coords = coords.astype(float)
    
    def angulo_entre(a, b):
        n = np.linalg.norm(a) * np.linalg.norm(b)
        if n == 0: return 0.0
        return math.degrees(math.acos(np.clip(np.dot(a, b) / n, -1, 1)))

    # Referencial Vetorial Gravitacional Estável (Eixo Y aponta para baixo na imagem)
    vetor_vertical = np.array([0.0, -1.0, 0.0])

    # Construção de vetores biomecânicos centrais
    vec_tronco = coords[J["pescoco"]] - coords[J["quadril_c"]]
    vec_pescoco = coords[J["cabeca"]] - coords[J["pescoco"]]
    
    vec_femur_e = coords[J["joelho_e"]] - coords[J["quadril_e"]]
    vec_femur_d = coords[J["joelho_d"]] - coords[J["quadril_d"]]
    
    # Classificação postural (Sentado vs Em Pé)
    ang_femur_vertical_e = angulo_entre(vec_femur_e, vetor_vertical)
    ang_femur_vertical_d = angulo_entre(vec_femur_d, vetor_vertical)
    ang_femur_medio = (ang_femur_vertical_e + ang_femur_vertical_d) / 2.0
    esta_sentado = ang_femur_medio > 45.0

    # 1. Avaliação do Tronco (Zonas de tolerância baseadas na ISO 11226)
    ang_tronco_vertical = angulo_entre(vec_tronco, vetor_vertical)
    if ang_tronco_vertical <= 15.0:  # Deadzone ampliada de 8° para 15° (Postura neutra)
        pen_tronco = 0.0
    elif ang_tronco_vertical <= 30.0:
        pen_tronco = ((ang_tronco_vertical - 15.0) / 15.0) * 20.0
    elif ang_tronco_vertical <= 60.0:
        pen_tronco = 20.0 + ((ang_tronco_vertical - 30.0) / 30.0) * 40.0
    else:
        pen_tronco = 60.0 + (min(ang_tronco_vertical - 60.0, 30.0) / 30.0) * 40.0

    if esta_sentado:
        ang_joelho_e = angulo_entre(coords[J["tornozelo_e"]] - coords[J["joelho_e"]], -vec_femur_e)
        ang_joelho_d = angulo_entre(coords[J["tornozelo_d"]] - coords[J["joelho_d"]], -vec_femur_d)
        desvio_joelho = (abs(ang_joelho_e - 90.0) + abs(ang_joelho_d - 90.0)) / 2.0
        if desvio_joelho > 40.0:  # Suavizado de 30° para 40° para acomodar extensão natural de pernas
            pen_tronco = min(100.0, pen_tronco + 10.0)

    # 2. Correção Cervical (Pescoço avaliado em relação à Vertical Gravitacional)
    ang_pescoco_vertical = angulo_entre(vec_pescoco, vetor_vertical)
    if ang_pescoco_vertical <= 20.0:  # Deadzone realista de 20° para suportar a curvatura anatômica natural
        pen_pescoco = 0.0
    elif ang_pescoco_vertical <= 40.0:
        pen_pescoco = ((ang_pescoco_vertical - 20.0) / 20.0) * 25.0
    else:
        pen_pescoco = 25.0 + (min(ang_pescoco_vertical - 40.0, 30.0) / 30.0) * 75.0

    # 3. Desnível de Ombros
    vec_ombros = coords[J["ombro_e"]] - coords[J["ombro_d"]]
    dist_ombros = np.linalg.norm(vec_ombros[:2]) + 1e-6
    desnivel_om = abs(coords[J["ombro_e"]][1] - coords[J["ombro_d"]][1])
    proporcao_ombros = desnivel_om / dist_ombros
    pen_ombros = 0.0 if proporcao_ombros < 0.06 else min((proporcao_ombros - 0.06) / 0.14, 1.0) * 100.0

    # 4. Desnível Pélvico
    vec_quadril = coords[J["quadril_e"]] - coords[J["quadril_d"]]
    dist_quadril = np.linalg.norm(vec_quadril[:2]) + 1e-6
    desnivel_qu = abs(coords[J["quadril_e"]][1] - coords[J["quadril_d"]][1])
    proporcao_quadril = desnivel_qu / dist_quadril
    limite_quadril = 0.10 if esta_sentado else 0.06
    pen_quadril = 0.0 if proporcao_quadril < limite_quadril else min((proporcao_quadril - limite_quadril) / 0.14, 1.0) * 100.0

    # 5. Avaliação Funcional de Ombros/Braços (Fator de risco real: elevação sem suporte)
    vec_braco_e = coords[J["cotovelo_e"]] - coords[J["ombro_e"]]
    vec_braco_d = coords[J["cotovelo_d"]] - coords[J["ombro_d"]]
    
    # Ângulo de elevação do braço em relação à gravidade
    elev_ombro_e = angulo_entre(vec_braco_e, vetor_vertical)
    elev_ombro_d = angulo_entre(vec_braco_d, vetor_vertical)
    
    # Consideramos risco apenas braços erguidos de forma severa (acima de 60 graus em relação à linha neutra)
    infração_ombro_e = max(0.0, elev_ombro_e - 60.0)
    infração_ombro_d = max(0.0, elev_ombro_d - 60.0)
    media_infracao_ombros = (infração_ombro_e + infração_ombro_d) / 2.0
    
    # Penalização macia para tarefas de alcance normais
    pen_ombros_elevados = min(media_infracao_ombros / 45.0, 1.0) * 40.0

    # Ponderação Industrial Balanceada para Ambientes Dinâmicos
    # Reduzimos o peso do pescoço e ombros para priorizar o Tronco e Quadril
    score = 100.0 - (pen_tronco * 0.40 + pen_pescoco * 0.20 + pen_ombros * 0.10 + pen_quadril * 0.15 + pen_ombros_elevados * 0.15)
    score_final = max(0.0, min(100.0, score))
    
    estado_tag = "Sentado" if esta_sentado else "Em Pe"
    
    return float(score_final), {
        "tronco": pen_tronco, "pescoco": pen_pescoco, "ombros": pen_ombros, 
        "ombros_elevados": pen_ombros_elevados, "estado_postural": estado_tag
    }

class HistoricoColaborador:
    def __init__(self, tracking_id, jts_inicial=None):
        self.tracking_id      = tracking_id
        self.centroide        = (0, 0)
        self.last_seen        = time.time()
        self.historico_reba   = deque(maxlen=TAMANHO_JANELA)
        self.historico_ergo   = deque(maxlen=TAMANHO_JANELA)
        self.estado_atual      = "APTO"
        self.cor_atual         = (0, 200, 0)
        self.ts_ruim          = None
        self.ts_critico       = None
        self.ts_bom           = None
        self.ts_inicio_inapto = None
        self.rel_atencao      = False
        self.rel_inapto       = False
        self.ultimo_salvamento = 0.0
        self.ultimas_penalidades = {}
        self.filtro_pose = OneEuroFilter(jts_inicial, min_cutoff=0.6, beta=0.015) if jts_inicial is not None else None

banco_historicos = {}
proximo_id = 0
estimador_perspectiva = EstimadorPerspectiva()

# ══════════════════════════════════════════════════════════════
# MÁQUINA DE ESTADOS FILTRADA (HISTERESE TEMPORAL SIMÉTRICA)
# ══════════════════════════════════════════════════════════════
def atualizar_maquina_estados(historico, reba_medio, score_medio):
    agora = time.time()
    
    # Thresholds calibrados para a realidade operacional (Apto até score 70)
    ruim     = (5 <= reba_medio <= 6) or (55 <= score_medio < 70)
    critico  = (reba_medio >= 7)      or (score_medio < 55)
    adequado = (reba_medio <= 4)      and (score_medio >= 70)

    if historico.estado_atual == "APTO":
        historico.ts_bom = None
        historico.ts_inicio_inapto = None
        if critico or ruim:
            if historico.ts_ruim is None: historico.ts_ruim = agora
            elif agora - historico.ts_ruim >= TEMPO_PARA_ATENCAO:
                historico.estado_atual = "ATENCAO"
                historico.cor_atual    = (0, 165, 255)
                historico.ts_ruim      = None
                historico.rel_atencao  = True
        else: historico.ts_ruim = None

    elif historico.estado_atual == "ATENCAO":
        historico.ts_ruim = None
        historico.ts_inicio_inapto = None
        if critico:
            if historico.ts_critico is None: historico.ts_critico = agora
            elif agora - historico.ts_critico >= TEMPO_PARA_INAPTO:
                historico.estado_atual = "INAPTO"
                historico.cor_atual    = (0, 0, 255)
                historico.ts_critico   = None
                historico.rel_inapto   = True
        else: historico.ts_critico = None
        
        if adequado:
            if historico.ts_bom is None: historico.ts_bom = agora
            elif agora - historico.ts_bom >= TEMPO_PARA_RECUPERAR:
                historico.estado_atual = "APTO"
                historico.cor_atual    = (0, 200, 0)
                historico.ts_bom       = None
                historico.rel_atencao  = False
                historico.rel_inapto   = False
        else: historico.ts_bom = None

    elif historico.estado_atual == "INAPTO":
        historico.ts_critico = None
        historico.ts_ruim    = None
        if historico.ts_inicio_inapto is None: historico.ts_inicio_inapto = agora
        
        # Filtro de histerese para recuperação facilitada se o colaborador corrigir a postura
        if adequado or not critico:
            if historico.ts_bom is None: historico.ts_bom = agora
            elif agora - historico.ts_bom >= TEMPO_PARA_RECUPERAR:
                historico.estado_atual   = "APTO"
                historico.cor_atual      = (0, 200, 0)
                historico.ts_bom         = None
                historico.ts_inicio_inapto = None
                historico.rel_atencao    = False
                historico.rel_inapto     = False
        else: historico.ts_bom = None

    return historico.estado_atual, historico.cor_atual

def renderizar_3d(jts3d, elev, azim, penalidades):
    jts = jts3d.copy()
    origem = jts[J["quadril_c"]].copy()
    jts -= origem

    comp_coluna = np.linalg.norm(jts[J["pescoco"]] - jts[J["quadril_c"]])
    if comp_coluna > 1e-3:
        jts /= comp_coluna

    x_plot = -jts[:, 0]
    y_plot =  jts[:, 2]
    z_plot = -jts[:, 1]

    fig = plt.figure(figsize=(6, 6), dpi=100, facecolor='#0d0d0d')
    ax  = fig.add_subplot(111, projection='3d', facecolor='#0d0d0d')

    conexoes = [
        (J["quadril_c"], J["quadril_d"]), (J["quadril_d"], J["joelho_d"]), (J["joelho_d"],  J["tornozelo_d"]),
        (J["quadril_c"], J["quadril_e"]), (J["quadril_e"], J["joelho_e"]), (J["joelho_e"],  J["tornozelo_e"]),
        (J["quadril_c"], J["coluna_b"]), (J["coluna_b"],  J["coluna_m"]), (J["coluna_m"],  J["pescoco"]), (J["pescoco"],   J["cabeca"]),
        (J["pescoco"],   J["ombro_d"]), (J["ombro_d"],   J["cotovelo_d"]), (J["cotovelo_d"], J["pulso_d"]),
        (J["pescoco"],   J["ombro_e"]), (J["ombro_e"],   J["cotovelo_e"]), (J["cotovelo_e"], J["pulso_e"]),
    ]

    def cor_segmento(j1, j2):
        if (j1 in [J["coluna_b"], J["coluna_m"], J["pescoco"]]) and penalidades.get("tronco", 0) > 40:
            return '#FF1744', 5.0
        d = {J["quadril_d"], J["joelho_d"], J["tornozelo_d"], J["ombro_d"], J["cotovelo_d"], J["pulso_d"]}
        e = {J["quadril_e"], J["joelho_e"], J["tornozelo_e"], J["ombro_e"], J["cotovelo_e"], J["pulso_e"]}
        if j1 in d or j2 in d: return '#2979FF', 3.8
        if j1 in e or j2 in e: return '#FF9100', 3.8
        return '#00E676', 4.0

    for j1, j2 in conexoes:
        if j1 < len(jts) and j2 < len(jts):
            cor, lw = cor_segmento(j1, j2)
            ax.plot([x_plot[j1], x_plot[j2]], [y_plot[j1], y_plot[j2]], [z_plot[j1], z_plot[j2]], color=cor, linewidth=lw, solid_capstyle='round')

    ax.scatter(x_plot, y_plot, z_plot, c='#FFFFFF', s=25, edgecolors='#333333', linewidths=0.5, zorder=5)

    todos = np.concatenate([x_plot, y_plot, z_plot])
    margem = max(np.max(np.abs(todos)) * 1.1, 0.6)
    ax.set_xlim3d([-margem, margem])
    ax.set_ylim3d([-margem, margem])
    ax.set_zlim3d([-margem, margem])
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)

    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor('#222222')

    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.grid(True, linestyle=':', alpha=0.1, color='#FFFFFF')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.02, facecolor='#0d0d0d')
    buf.seek(0)
    img_pil = Image.open(buf)
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    ax.cla()
    fig.clf()
    plt.close(fig)
    del fig, ax
    return img_bgr

def montar_relatorio(frame_2d, img_3d, estado, reba, score, inclinacao, ts, tracking_id, tempo_ruim, tag_postural):
    h = frame_2d.shape[0]
    ratio = h / img_3d.shape[0]
    w_3d  = int(img_3d.shape[1] * ratio)
    img_3d_r = cv2.resize(img_3d, (w_3d, h))

    painel_w = 420
    painel = np.zeros((h, painel_w, 3), dtype=np.uint8)
    painel[:] = (20, 20, 20)

    cv2.rectangle(painel, (0, 0), (painel_w, h), (35, 35, 35), 2)
    
    cor_status = (0, 0, 255) if estado == "INAPTO" else (0, 165, 255)
    cv2.putText(painel, f"LAUDO ERGONOMICO INDUSTRIAL", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(painel, f"STATUS: {estado}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_status, 2, cv2.LINE_AA)
    
    cv2.line(painel, (20, 95), (painel_w - 20, 95), (50, 50, 50), 1)

    infos = [
        f"ID do Colaborador: {tracking_id}",
        f"Modo Detectado: {tag_postural}",
        f"Timestamp Evento: {ts}",
        f"Tempo Concorrente Ruim: {tempo_ruim:.1f}s",
        f"Metodo de Analise: REBA + Bio3D v2",
        f"Pontuacao REBA: {reba:.1f}",
        f"Score Global Saude: {score:.1f}/100",
        f"Inclinacao Tronco: {inclinacao:.1f} deg",
    ]
    
    y_pos = 130
    for txt in infos:
        cv2.putText(painel, txt, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
        y_pos += 28

    cv2.line(painel, (20, y_pos), (painel_w - 20, y_pos), (50, 50, 50), 1)
    y_pos += 30
    cv2.putText(painel, "Fatores Gravitacionais e Desvios:", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
    
    fatores = [
        "Articulacoes em Risco: Flexao de Tronco/Cervical",
        "Elevacao Prolongada de Ombros Sem Suporte",
        "Ajuste Sugerido: Verificar ergonomia do posto",
    ]
    for fat in fatores:
        y_pos += 25
        cv2.putText(painel, f"- {fat}", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)

    sep = np.zeros((h, 2, 3), dtype=np.uint8)
    sep[:] = (45, 45, 45)
    return np.hstack([frame_2d, sep, img_3d_r, sep, painel])

def processar_salvamento_assincrono(tracking_id, frame_snap, jts3d_snap, elev, azim, inclinacao, classificacao, reba_med, ergo_med, penalidades, tempo_ruim):
    try:
        img_3d = renderizar_3d(jts3d_snap, elev, azim, penalidades)
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        ts_file = time.strftime("%Y%m%d_%H%M%S")
        
        tag_postural = penalidades.get("estado_postural", "N/A")
        relatorio = montar_relatorio(frame_snap, img_3d, classificacao, reba_med, ergo_med, inclinacao, ts_str, tracking_id, tempo_ruim, tag_postural)
        
        caminho = os.path.join("output", f"inapto_col{tracking_id}_{ts_file}.jpg")
        cv2.imwrite(caminho, relatorio)
        print(f"📸 [THREAD PARALELA] Relatorio salvo com sucesso para o ID: {tracking_id} -> {caminho}")
    except Exception as e:
        print(f"⚠️ Erro ao processar salvamento assincrono para o ID {tracking_id}: {e}")

def encontrar_webcam():
    for idx in range(5):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret and idx != 0: return idx
    return 0

def carregar_modelos():
    pose = Res50_Mobilenetv2_RLE()
    pose.load_state_dict(torch.load(MODEL_PATH, weights_only=True), strict=False)
    pose.to(CTX).eval()
    yolo = YOLO(DET_MODEL_PATH)
    yolo.to(CTX)
    return pose, yolo

def detectar_pessoas(img_bgr, yolo_model):
    res   = yolo_model(img_bgr, verbose=False, classes=[0], conf=CONFIANCA_YOLO)
    boxes = []
    for r in res:
        for box in r.boxes.xyxy.cpu().numpy():
            if (box[2]-box[0])*(box[3]-box[1]) > 100:
                boxes.append([(box[0],box[1]),(box[2],box[3])])
    return boxes

def processar_frame(img_bgr, pose_model, yolo_model):
    global proximo_id, banco_historicos
    height, width = img_bgr.shape[:2]
    agora_tempo = time.time()
    
    frame_limpo_snapshot = img_bgr.copy()
    boxes = detectar_pessoas(img_bgr, yolo_model)
    if not boxes:
        return img_bgr

    with banco_lock:
        banco_historicos = {k: v for k, v in banco_historicos.items() if agora_tempo - v.last_seen < 5.0}

    img_batch, k_batch, meta_batch, box_indices_mapeados = [], [], [], []
    
    for box in boxes:
        cx = (box[0][0] + box[1][0]) / 2.0
        cy = (box[0][1] + box[1][1]) / 2.0
        
        id_atribuido = None
        menor_distancia = 250.0
        
        with banco_lock:
            for tid, h_obj in banco_historicos.items():
                dist = math.sqrt((cx - h_obj.centroide[0])**2 + (cy - h_obj.centroide[1])**2)
                if dist < menor_distancia:
                    menor_distancia = dist
                    id_atribuido = tid
                    
            if id_atribuido is None:
                id_atribuido = proximo_id
                proximo_id += 1
                banco_historicos[id_atribuido] = HistoricoColaborador(id_atribuido, None)
                
            banco_historicos[id_atribuido].centroide = (cx, cy)
            banco_historicos[id_atribuido].last_seen = agora_tempo
            
        box_indices_mapeados.append(id_atribuido)

        crop, bbox = ProcessBox(box, img_bgr, input_size)
        k = np.array([math.sqrt(bbox_real[0]*bbox_real[1]*focal[0]*focal[1]/(bbox[2]*bbox[3]))]).astype(np.float32)
        img_batch.append(crop)
        k_batch.append(torch.FloatTensor(k))
        meta_batch.append(bbox)

    if not img_batch:
        return img_bgr

    with torch.no_grad():
        out = pose_model(torch.stack(img_batch).to(CTX), torch.stack(k_batch).to(CTX))

    jts_b   = out.pred_jts.detach().cpu().numpy()
    vals_b  = out.maxvals.detach().cpu().numpy()
    root_b  = out.pred_root.detach().cpu().numpy()

    for idx_batch in range(len(img_batch)):
        if np.mean(vals_b[idx_batch]) < MIN_KEYPOINT_CONFIDENCE:
            continue

        target_id = box_indices_mapeados[idx_batch]
        
        with banco_lock:
            h = banco_historicos[target_id]

        pred_jts  = jts_b[idx_batch]
        score     = vals_b[idx_batch]
        root      = root_b[idx_batch]
        bbox      = meta_batch[idx_batch]

        # Lazy Initialization resiliente contra quebra de shapes (32, 3) do OneEuroFilter
        if h.filtro_pose is None or h.filtro_pose.x_prev.shape != pred_jts.shape:
            h.filtro_pose = OneEuroFilter(pred_jts, min_cutoff=0.6, beta=0.015)

        pred_jts = h.filtro_pose(agora_tempo, pred_jts)

        _, reba_score = REBA(pred_jts)
        score_ergo, penalidades = calcular_score_ergonomico(pred_jts)
        
        h.historico_reba.append(reba_score)
        h.historico_ergo.append(score_ergo)
        reba_med  = float(np.mean(h.historico_reba))
        ergo_med  = float(np.mean(h.historico_ergo))

        classificacao, cor = atualizar_maquina_estados(h, reba_med, ergo_med)
        pred_jts_real = pre2coord(pred_jts, input_size, bbox, output_3d=True)

        jts3d = pred_jts_real.copy()
        jts3d[:, 2] = jts3d[:, 2] * 2000 + root[0, 2]
        jts3d = pixel2cam(jts3d, focal, [width/2, height/2])

        elev, azim   = estimador_perspectiva.estimar(jts3d)
        inclinacao   = estimador_perspectiva.estimar_inclinacao_tronco(jts3d)

        pred_2d = np.concatenate([pred_jts_real[:,:2], score], axis=1)
        img_bgr = Vis_keypoints_2d(img_bgr, pred_2d, r=4, lw=4)

        tempo_inapto = 0.0
        if classificacao == "INAPTO":
            if h.ts_inicio_inapto is None: h.ts_inicio_inapto = time.time()
            tempo_inapto = time.time() - h.ts_inicio_inapto

            if tempo_inapto >= TEMPO_PARA_RENDER_3D:
                if agora_tempo - h.ultimo_salvamento >= COOLDOWN_CAPTURA:
                    h.ultimo_salvamento = agora_tempo
                    
                    t = threading.Thread(
                        target=processar_salvamento_assincrono,
                        args=(h.tracking_id, frame_limpo_snapshot, jts3d.copy(), elev, azim, inclinacao, 
                              classificacao, reba_med, ergo_med, penalidades, tempo_inapto),
                        daemon=True
                    )
                    t.start()

        xmin, ymin = np.min(pred_jts_real[:,:2], axis=0)
        sc = max(height, width) / 1000
        fs = max(0.45, 0.55 * sc)
        lw_t = max(1, int(1.8 * sc))
        gap = int(28 * sc)
        tx = int(xmin)
        ty = max(int(0.82 * ymin), 25)

        tag_pos = penalidades.get("estado_postural", "Em Pe")
        cv2.putText(img_bgr, f"ID: {h.tracking_id} [{tag_pos}] | REBA: {reba_med:.1f}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (240,240,240), lw_t, cv2.LINE_AA)
        cv2.putText(img_bgr, f"Ergo: {ergo_med:.0f}/100", (tx, ty+gap), cv2.FONT_HERSHEY_SIMPLEX, fs, (210,210,210), lw_t, cv2.LINE_AA)
        
        if agora_tempo - h.ultimo_salvamento < COOLDOWN_CAPTURA:
            label = f"{classificacao} [ARQUIVADO]"
        else:
            label = f"{classificacao} (Captura {max(0, TEMPO_PARA_RENDER_3D - tempo_inapto):.0f}s)" if classificacao == "INAPTO" else classificacao
            
        cv2.putText(img_bgr, label, (tx, ty+gap*2), cv2.FONT_HERSHEY_SIMPLEX, fs, cor, lw_t+1, cv2.LINE_AA)

    return img_bgr

def main():
    pose_model, yolo_model = carregar_modelos()
    cam_idx = CAMERA_INDEX if CAMERA_INDEX != 1 else encontrar_webcam()
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened(): return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    os.makedirs("output", exist_ok=True)
    frame_count = 0
    ultimo_proc = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Câmera na orientação normal: não aplicar rotação no frame.
        # Todo o processamento recebe a imagem exatamente como vem da webcam.

        frame_count += 1
        
        if frame_count % 2 == 0:
            try:
                ultimo_proc = processar_frame(frame.copy(), pose_model, yolo_model)
            except Exception as e:
                print(f"⚠️ Falha no processamento do frame {frame_count}: {e}")
                ultimo_proc = frame

        display = ultimo_proc if ultimo_proc is not None else frame
        cv2.imshow("Monitoramento Ergonomico Real-Time | Bio3D", display)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), ord('Q')]: 
            break
        elif key in [ord('r'), ord('R')]: 
            with banco_lock:
                banco_historicos.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()