"""
PropVision AI · Real-ESRGAN Super-Resolution
Run:
    pip install torch torchvision pillow numpy streamlit basicsr facexlib gfpgan
    pip install realesrgan
    streamlit run app.py
"""

import io
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PropVision AI · Super-Resolution",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {
  --bg:#0d0f14;--surface:#13161f;--border:#1e2330;
  --accent:#c8a96e;--accent2:#e8c98e;--text:#e8e4dc;
  --muted:#7a7d8a;--success:#4caf82;--radius:12px;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background-color:var(--bg);color:var(--text);}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:2rem 2.5rem 4rem;max-width:1300px;}
.hero{text-align:center;padding:3rem 1rem 2rem;
  background:radial-gradient(ellipse 80% 60% at 50% 0%,rgba(200,169,110,0.12) 0%,transparent 70%);
  border-bottom:1px solid var(--border);margin-bottom:2rem;}
.hero-label{font-size:0.72rem;letter-spacing:0.25em;text-transform:uppercase;color:var(--accent);margin-bottom:0.6rem;}
.hero-title{font-family:'DM Serif Display',serif;font-size:clamp(2rem,5vw,3.5rem);
  line-height:1.1;color:var(--text);margin:0 0 0.8rem;}
.hero-title em{font-style:italic;color:var(--accent);}
.hero-sub{color:var(--muted);font-size:1rem;font-weight:300;max-width:560px;margin:0 auto;line-height:1.6;}
.card{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);padding:1.4rem 1.6rem;margin-bottom:1.2rem;}
.img-panel{background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);overflow:hidden;}
.img-panel-header{padding:0.7rem 1rem;border-bottom:1px solid var(--border);}
.img-panel-badge{font-size:0.62rem;letter-spacing:0.18em;text-transform:uppercase;
  padding:0.2rem 0.6rem;border-radius:20px;font-weight:600;}
.badge-input{background:rgba(122,125,138,0.18);color:var(--muted);}
.badge-output{background:rgba(200,169,110,0.18);color:var(--accent);}
.img-panel-body{padding:1rem;}
.stats-row{display:flex;gap:0.8rem;flex-wrap:wrap;margin-top:0.6rem;}
.stat-chip{background:rgba(255,255,255,0.04);border:1px solid var(--border);
  border-radius:8px;padding:0.4rem 0.8rem;font-size:0.78rem;color:var(--muted);}
.stat-chip b{color:var(--text);font-weight:500;}
.status-bar{background:var(--surface);border:1px solid var(--border);
  border-left:3px solid var(--accent);border-radius:var(--radius);
  padding:1rem 1.2rem;font-size:0.88rem;color:var(--muted);margin:1rem 0;}
.status-bar b{color:var(--accent);}
section[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--border);}
.stButton>button{width:100%;
  background:linear-gradient(135deg,var(--accent) 0%,var(--accent2) 100%) !important;
  color:#0d0f14 !important;font-family:'DM Sans',sans-serif !important;
  font-weight:600 !important;font-size:0.9rem !important;border:none !important;
  border-radius:10px !important;padding:0.7rem 1.4rem !important;}
.stDownloadButton>button{width:100%;background:rgba(200,169,110,0.1) !important;
  color:var(--accent) !important;border:1px solid var(--accent) !important;
  border-radius:10px !important;font-weight:500 !important;}
hr{border-color:var(--border) !important;margin:1.5rem 0 !important;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# RRDB ARCHITECTURE (Real-ESRGAN backbone)
# ─────────────────────────────────────────────────────────────────────────────

def make_layer(block, n_layers):
    return nn.Sequential(*[block() for _ in range(n_layers)])


class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super().__init__()
        self.conv1 = nn.Conv2d(nf,      gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf+gc,   gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf+gc*2, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf+gc*3, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf+gc*4, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x,  x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x,  x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x,  x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.RDB1 = ResidualDenseBlock(nf, gc)
        self.RDB2 = ResidualDenseBlock(nf, gc)
        self.RDB3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.RDB3(self.RDB2(self.RDB1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """
    Real-ESRGAN RRDB network.
    num_block=23 for x4 model, num_block=6 for anime/small models.
    """
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64,
                 num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale

        self.conv_first  = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body        = make_layer(lambda: RRDB(num_feat, num_grow_ch), num_block)
        self.conv_body   = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # upsample
        self.conv_up1    = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2    = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        if scale == 8:
            self.conv_up3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr     = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last   = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu       = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat  = self.conv_first(x)
        body  = self.conv_body(self.body(feat))
        feat  = feat + body
        feat  = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat  = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        if self.scale == 8:
            feat = self.lrelu(self.conv_up3(F.interpolate(feat, scale_factor=2, mode='nearest')))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
MODELS = {
    "🏠 Real-ESRGAN ×4  (Best for Photos)": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "filename": "RealESRGAN_x4plus.pth",
        "num_block": 23,
        "scale": 4,
    },
    "🏢 Real-ESRGAN ×2  (Gentle Upscale)": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "filename": "RealESRGAN_x2plus.pth",
        "num_block": 23,
        "scale": 2,
    },
    "🖼️  Real-ESRGAN ×4 Anime  (Renders/CG)": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "num_block": 6,
        "scale": 4,
    },
}

WEIGHTS_DIR = Path("weights")
WEIGHTS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_device():
    if torch.cuda.is_available():          return torch.device("cuda")
    if torch.backends.mps.is_available():  return torch.device("mps")
    return torch.device("cpu")


def download_weights(url: str, dest: Path, prog):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return
    def _hook(count, block_size, total_size):
        if total_size > 0:
            prog.progress(min(count * block_size / total_size, 1.0),
                          text="Downloading model…")
    urllib.request.urlretrieve(url, dest, reporthook=_hook)



@st.cache_resource(show_spinner=False)
def load_model(model_key):
    info   = MODELS[model_key]
    device = get_device()
    dest   = WEIGHTS_DIR / info["filename"]

    prog = st.progress(0.0, text="Downloading model weights…")
    download_weights(info["url"], dest, prog)
    prog.empty()

    state = torch.load(dest, map_location="cpu")
    payload = None
    for key in ("params_ema", "params", "state_dict"):
        if key in state:
            payload = state[key]
            break
    if payload is None:
        payload = state

    # Fix lowercase key mismatch: rdb1 → RDB1 etc.
    remapped = {}
    for k, v in payload.items():
        new_k = k
        new_k = new_k.replace(".rdb1.", ".RDB1.")
        new_k = new_k.replace(".rdb2.", ".RDB2.")
        new_k = new_k.replace(".rdb3.", ".RDB3.")
        remapped[new_k] = v

    # Build correct RRDBNet model from registry info
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3,
        num_feat=64,
        num_block=info["num_block"],
        num_grow_ch=32,
        scale=info["scale"]
    )

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    critical = [k for k in missing if "conv" in k]
    if critical:
        raise RuntimeError(f"Model load failed: critical keys missing: {critical[:3]}")

    model.eval().to(device)
    return model, info["scale"], device



def pil_to_tensor(img: Image.Image, device) -> torch.Tensor:
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.squeeze(0).permute(1, 2, 0).cpu().float().clamp(0.0, 1.0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def tile_inference(model, lr_t: torch.Tensor, scale: int,
                   tile: int = 256, overlap: int = 32) -> torch.Tensor:
    b, c, h, w = lr_t.shape
    device  = lr_t.device
    stride  = tile - overlap
    h_idx   = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
    w_idx   = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]

    out_h, out_w = h * scale, w * scale
    E = torch.zeros(b, c, out_h, out_w, device=device)
    W = torch.zeros_like(E)

    # Pre-compute hann blend window
    out_tile = tile * scale
    cy = torch.hann_window(out_tile, periodic=False, device=device)
    cx = torch.hann_window(out_tile, periodic=False, device=device)
    blend = (cy.unsqueeze(1) * cx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

    total = len(h_idx) * len(w_idx)
    done  = 0
    bar   = st.progress(0, text=f"Processing tile 1 / {total}…")

    with torch.inference_mode():
        for hi in h_idx:
            for wi in w_idx:
                patch = lr_t[:, :, hi:hi + tile, wi:wi + tile]
                out   = model(patch).clamp(0, 1)
                oH, oW = out.shape[2], out.shape[3]
                bm    = blend[:, :, :oH, :oW]
                oh, ow = hi * scale, wi * scale
                E[:, :, oh:oh + oH, ow:ow + oW] += out * bm
                W[:, :, oh:oh + oH, ow:ow + oW] += bm
                done += 1
                bar.progress(done / total, text=f"Processing tile {done} / {total}…")

    bar.empty()
    return (E / W.clamp(min=1e-8)).clamp(0, 1)


def run_sr(model, scale: int, device, img: Image.Image,
           tile: int, overlap: int) -> Image.Image:
    lr_t = pil_to_tensor(img, device)
    h, w = lr_t.shape[2], lr_t.shape[3]
    with torch.inference_mode():
        if h <= tile and w <= tile:
            sr_t = model(lr_t).clamp(0, 1)
        else:
            sr_t = tile_inference(model, lr_t, scale, tile, overlap)
    return tensor_to_pil(sr_t)


def image_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("#### ⚙️ Configuration")
    model_key = st.selectbox("Enhancement Model", list(MODELS.keys()))

    st.markdown("---")
    st.markdown("#### 🔧 Inference Settings")
    tile_size    = st.slider("Tile size (pixels)", 64, 512, 384, 64,
                             help="Lower = less RAM usage. 256 recommended for CPU.")
    tile_overlap = st.slider("Tile overlap", 16, 128, 64, 16,
                             help="Higher = smoother tile boundaries.")

    st.markdown("---")
    device     = get_device()
    scale_info = MODELS[model_key]["scale"]
    d_icon     = "⚡" if str(device) != "cpu" else "💻"
    st.markdown(f"**Device:** {d_icon} `{str(device).upper()}`")
    st.markdown(f"**Upscale:** `{scale_info}×`")
    if str(device) == "cpu":
        st.warning("⚠️ Running on CPU — expect 3–10 min per image.")

    st.markdown("---")
    st.markdown("""
    **Model Guide:**
    - 🏠 **×4 Real-ESRGAN** — Best for property photos, interiors, exteriors
    - 🏢 **×2 Gentle** — Mild upscale, preserves original look closely  
    - 🖼️ **×4 Anime** — Best for CGI renders, floorplans, illustrations
    """)


# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-label">Powered by Real-ESRGAN</div>
  <h1 class="hero-title">PropVision <em>AI</em></h1>
  <p class="hero-sub">
    Transform low-resolution property images into sharp, natural, 
    photorealistic high-resolution output using Real-ESRGAN deep learning.
  </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Drop your low-resolution property image here",
    type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"])

if uploaded is None:
    st.markdown("""
    <div class="status-bar">
      <b>How it works:</b> Upload any property image → choose a model →
      click <em>Enhance Image</em> → download the sharp, high-resolution result.
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, icon, title, body in zip(
        [c1, c2, c3], ["🏠", "🏢", "🖼️"],
        ["Interior / Exterior Photos", "Gentle Upscale", "Renders / CG / Floorplans"],
        ["Use <b>Real-ESRGAN ×4</b> — restores natural textures, sharpens edges without artifacts.",
         "Use <b>Real-ESRGAN ×2</b> — doubles resolution while keeping the image looking natural.",
         "Use <b>Anime ×4</b> — best for CGI renders, floorplan diagrams, and illustrations."]):
        with col:
            st.markdown(f"""
            <div class="card">
              <div style="font-size:1.8rem;margin-bottom:0.5rem">{icon}</div>
              <div style="font-weight:600;margin-bottom:0.4rem">{title}</div>
              <div style="color:var(--muted);font-size:0.84rem;line-height:1.5">{body}</div>
            </div>""", unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY + ENHANCE
# ─────────────────────────────────────────────────────────────────────────────
input_img = Image.open(uploaded).convert("RGB")
iw, ih    = input_img.size

col_in, col_out = st.columns(2, gap="large")

with col_in:
    st.markdown("""
    <div class="img-panel">
      <div class="img-panel-header">
        <span class="img-panel-badge badge-input">Input</span>
        &nbsp;&nbsp;Low-resolution source
      </div>""", unsafe_allow_html=True)
    st.image(input_img, use_container_width=True)
    st.markdown(f"""
      <div class="img-panel-body">
        <div class="stats-row">
          <div class="stat-chip">Size: <b>{iw} × {ih}</b></div>
          <div class="stat-chip">Format: <b>{uploaded.type.split("/")[1].upper()}</b></div>
          <div class="stat-chip">File: <b>{uploaded.size // 1024} KB</b></div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

with col_out:
    out_ph = st.empty()
    out_ph.markdown("""
    <div class="img-panel" style="min-height:320px;display:flex;
      align-items:center;justify-content:center;">
      <div style="text-align:center;color:var(--muted);padding:3rem">
        <div style="font-size:2.5rem;margin-bottom:0.8rem">✨</div>
        <div style="font-weight:500">Enhanced image will appear here</div>
        <div style="font-size:0.82rem;margin-top:0.3rem">
          Click <em>Enhance Image</em> below</div>
      </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
enhance_btn = st.button("✦  Enhance Image")


# ─────────────────────────────────────────────────────────────────────────────
# RENDER OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
def render_output(sr_img, scale, sr_bytes, stem):
    sw, sh = sr_img.size
    with col_out:
        out_ph.empty()
        st.markdown("""
        <div class="img-panel">
          <div class="img-panel-header">
            <span class="img-panel-badge badge-output">Enhanced</span>
            &nbsp;&nbsp;Real-ESRGAN output
          </div>""", unsafe_allow_html=True)
        st.image(sr_img, use_container_width=True)
        st.markdown(f"""
          <div class="img-panel-body">
            <div class="stats-row">
              <div class="stat-chip">Size: <b>{sw} × {sh}</b></div>
              <div class="stat-chip">Scale: <b>{scale}×</b></div>
              <div class="stat-chip">Model: <b>Real-ESRGAN</b></div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="status-bar" style="border-left-color:var(--success)">
      ✅ <b>Enhancement complete!</b>&nbsp;
      Output: {sw} × {sh} px &nbsp;·&nbsp; {scale}× upscale
    </div>""", unsafe_allow_html=True)

    st.download_button(
        "⬇  Download Enhanced Image",
        data=sr_bytes,
        file_name=f"{stem}_enhanced_{scale}x.png",
        mime="image/png",
        use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
if enhance_btn:
    with st.spinner("Loading Real-ESRGAN model…"):
        try:
            model, scale, device = load_model(model_key)
        except Exception as e:
            st.error(f"Model load failed: {e}")
            st.stop()

    try:
        pb = st.progress(0.3, text="Running enhancement…")
        sr_img   = run_sr(model, scale, device, input_img, tile_size, tile_overlap)
        pb.progress(1.0); pb.empty()
        sr_bytes = image_to_bytes(sr_img)
        stem     = Path(uploaded.name).stem
        st.session_state.update(sr_img=sr_img, sr_bytes=sr_bytes,
                                 scale=scale, model_key=model_key, stem=stem)
        render_output(sr_img, scale, sr_bytes, stem)
    except Exception as e:
        pb.empty()
        st.error(f"Enhancement failed: {e}")
        import traceback
        st.code(traceback.format_exc())

elif ("sr_img" in st.session_state and
      st.session_state.get("model_key") == model_key):
    render_output(st.session_state["sr_img"], st.session_state["scale"],
                  st.session_state["sr_bytes"], st.session_state["stem"])