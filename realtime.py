import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import numpy as np
import torch
import requests
import torchao
import viser

from lingbot_map.models.gct_stream import GCTStream
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map.utils.geometry import closed_form_inverse_se3_general

# =============================================================================
# Configuration
# =============================================================================
TARGET_SIZE   = 252
BATCH_SIZE    = 4
FRAME_SKIP    = 2
CONF_THRESHOLD = 1.5   # world_points_conf is ~2.1 so this passes everything
DOWNSAMPLE    = 8      # keep every Nth pixel per frame
POINT_SIZE    = 0.002  # larger — points are now in metric world space (~0-10m)
MAX_POINTS    = 400_000

# =============================================================================
# Helpers
# =============================================================================
_BATCHED_NDIMS = {
    "pose_enc": 3, "depth": 5, "depth_conf": 4, "world_points": 5,
    "world_points_conf": 4, "extrinsic": 4, "intrinsic": 4,
    "chunk_scales": 2, "chunk_transforms": 4, "images": 5,
}

def _squeeze_single_batch(key, value):
    batched_ndim = _BATCHED_NDIMS.get(key)
    if batched_ndim is None or not hasattr(value, "ndim"):
        return value
    if value.ndim == batched_ndim and value.shape[0] == 1:
        return value[0]
    return value

def postprocess(predictions, images):
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    extrinsic_4x4 = torch.zeros(
        (*extrinsic.shape[:-2], 4, 4), device=extrinsic.device, dtype=extrinsic.dtype
    )
    extrinsic_4x4[..., :3, :4] = extrinsic
    extrinsic_4x4[..., 3, 3] = 1.0
    extrinsic_4x4 = closed_form_inverse_se3_general(extrinsic_4x4)
    extrinsic = extrinsic_4x4[..., :3, :4]
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic
    predictions.pop("pose_enc_list", None)
    predictions.pop("images", None)
    for k in list(predictions.keys()):
        if isinstance(predictions[k], torch.Tensor):
            predictions[k] = _squeeze_single_batch(
                k, predictions[k].to("cpu", non_blocking=True)
            )
    images_cpu = images.to("cpu", non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return predictions, images_cpu

def unproject_to_world(predictions, images_cpu):
    """Unproject depth maps into world-space 3D points using extrinsic + intrinsic.

    world_points from the model are in a normalized local space — we need to
    use depth + camera matrices to get metric world coordinates.

    Args:
        predictions: postprocessed dict with keys:
            depth      (T, H, W, 1)  float32
            intrinsic  (T, 3, 3)     float32
            extrinsic  (T, 3, 4)     float32  (camera-to-world)
            world_points_conf (T, H, W) float32
        images_cpu: (T, C, H, W) float32 in [0,1]

    Returns:
        pts    (N, 3) float32 world-space XYZ
        colors (N, 3) uint8
    """
    depth     = predictions["depth"]      # (T, H, W, 1)
    K         = predictions["intrinsic"]  # (T, 3, 3)
    E         = predictions["extrinsic"]  # (T, 3, 4)  cam-to-world
    conf      = predictions.get("world_points_conf")  # (T, H, W)

    # Convert tensors to numpy
    if isinstance(depth, torch.Tensor):
        depth = depth.numpy()
    if isinstance(K, torch.Tensor):
        K = K.numpy()
    if isinstance(E, torch.Tensor):
        E = E.numpy()
    if isinstance(conf, torch.Tensor):
        conf = conf.numpy()

    imgs = images_cpu.numpy() if isinstance(images_cpu, torch.Tensor) else images_cpu
    # imgs: (T, C, H, W) -> (T, H, W, C)
    imgs = imgs.transpose(0, 2, 3, 1)

    T, H, W, _ = depth.shape

    all_pts  = []
    all_cols = []

    # Pixel grid — build once
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')  # (H, W)

    for t in range(T):
        d    = depth[t, :, :, 0]   # (H, W)
        Ki   = K[t]                 # (3, 3)
        Ei   = E[t]                 # (3, 4)  R | t  (cam-to-world)
        img  = imgs[t]              # (H, W, 3)

        # Confidence mask
        if conf is not None:
            mask = conf[t] > CONF_THRESHOLD
        else:
            mask = np.ones((H, W), dtype=bool)

        # Downsample mask — keep every Nth pixel
        ds_mask = np.zeros((H, W), dtype=bool)
        ds_mask[::DOWNSAMPLE, ::DOWNSAMPLE] = True
        mask = mask & ds_mask

        # Valid depth
        mask = mask & np.isfinite(d) & (d > 0)

        if mask.sum() == 0:
            continue

        xs_m = xs[mask].astype(np.float32)
        ys_m = ys[mask].astype(np.float32)
        d_m  = d[mask]

        # Back-project to camera space: P_cam = K^-1 * [x, y, 1] * depth
        fx, fy = Ki[0, 0], Ki[1, 1]
        cx, cy = Ki[0, 2], Ki[1, 2]

        X_cam = (xs_m - cx) / fx * d_m
        Y_cam = (ys_m - cy) / fy * d_m
        Z_cam = d_m

        P_cam = np.stack([X_cam, Y_cam, Z_cam], axis=1)  # (N, 3)

        # Transform to world space: P_world = R * P_cam + t
        R = Ei[:3, :3]   # (3, 3)
        t = Ei[:3,  3]   # (3,)
        P_world = (R @ P_cam.T).T + t  # (N, 3)

        # Remove non-finite world points
        finite = np.isfinite(P_world).all(axis=1)
        P_world = P_world[finite]

        # Colors
        colors = img[mask][finite]  # (N, 3) float [0,1]
        colors_u8 = (np.clip(colors, 0, 1) * 255).astype(np.uint8)

        all_pts.append(P_world.astype(np.float32))
        all_cols.append(colors_u8)

    if not all_pts:
        return None, None

    pts  = np.concatenate(all_pts,  axis=0)
    cols = np.concatenate(all_cols, axis=0)
    return pts, cols

# =============================================================================
# Model Setup
# =============================================================================
print(f"Initializing GCTStream at {TARGET_SIZE}x{TARGET_SIZE}...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GCTStream(
    img_size=TARGET_SIZE, patch_size=14, enable_3d_rope=True,
    max_frame_num=32, kv_cache_sliding_window=8, kv_cache_scale_frames=8,
    kv_cache_cross_frame_special=True, kv_cache_include_scale_frames=True,
    use_sdpa=False, camera_num_iterations=1,
)

print("Loading checkpoint...")
ckpt = torch.load("checkpoints/lingbot-map.pt", map_location=device, weights_only=False)
state_dict = ckpt.get("model", ckpt)

pos_embed_key = "aggregator.patch_embed.pos_embed"
if pos_embed_key in state_dict:
    old_pos = state_dict[pos_embed_key]
    if old_pos.shape[1] == 1370 and TARGET_SIZE == 252:
        print("Interpolating positional embeddings 518->252px...")
        cls_pos  = old_pos[:, :1, :]
        grid_pos = old_pos[:, 1:, :].reshape(1, 37, 37, 1024).permute(0, 3, 1, 2)
        grid_pos = torch.nn.functional.interpolate(
            grid_pos, size=(18, 18), mode="bicubic", align_corners=False
        )
        grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, 324, 1024)
        state_dict[pos_embed_key] = torch.cat([cls_pos, grid_pos], dim=1)

model.load_state_dict(state_dict, strict=False)

dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
print(f"Moving model to GPU (float32, autocast -> {dtype})...")
model = model.to(device=device)

print("Quantizing to INT8...")
torchao.quantization.quantize_(
    model, torchao.quantization.int8_dynamic_activation_int8_weight()
)
model.eval()

if hasattr(model, "aggregator"):
    for attr in ("_resnet_mean", "_resnet_std"):
        if hasattr(model.aggregator, attr):
            setattr(model.aggregator, attr,
                    getattr(model.aggregator, attr).to(device=device))

# =============================================================================
# Viser
# =============================================================================
print("Starting viser on port 8080...")
server = viser.ViserServer(port=8080)

_dummy = np.zeros((1, 3), dtype=np.float32)
_dummy_c = np.zeros((1, 3), dtype=np.uint8)
pc_handle = server.scene.add_point_cloud(
    name="/map/live",
    points=_dummy,
    colors=_dummy_c,
    point_size=POINT_SIZE,
)

all_points = np.empty((0, 3), dtype=np.float32)
all_colors = np.empty((0, 3), dtype=np.uint8)

# =============================================================================
# Stream Connection
# =============================================================================
NGROK_URL = "https://emphases-rosy-judgingly.ngrok-free.dev/"  # <--- UPDATE IF CHANGED

print(f"Connecting to {NGROK_URL}...")
headers = {"ngrok-skip-browser-warning": "true"}

try:
    stream_response = requests.get(NGROK_URL, headers=headers, stream=True, timeout=10)
    print(f"HTTP status: {stream_response.status_code}")
    if stream_response.status_code == 404:
        print("ERROR 404: Pi not serving on '/'."); exit()
    elif stream_response.status_code != 200:
        print(f"ERROR: status {stream_response.status_code}"); exit()
    print("Connected. Streaming...")
except requests.exceptions.ConnectionError as e:
    print(f"Connection error: {e}"); exit()
except requests.exceptions.Timeout:
    print("Timeout."); exit()
except Exception as e:
    print(f"Network error: {e}"); exit()

# =============================================================================
# Inference Loop
# =============================================================================
frame_buffer    = []
total_processed = 0
bytes_buffer    = bytes()
frame_count     = 0

try:
    for chunk in stream_response.iter_content(chunk_size=4096):
        bytes_buffer += chunk
        a = bytes_buffer.find(b'\xff\xd8')
        b = bytes_buffer.find(b'\xff\xd9')

        if a != -1 and b != -1:
            if a < b:
                jpg = bytes_buffer[a:b+2]
                bytes_buffer = bytes_buffer[b+2:]
                frame_bgr = cv2.imdecode(
                    np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                )

                if frame_bgr is not None:
                    frame_count += 1
                    if frame_count % FRAME_SKIP != 0:
                        continue

                    frame_bgr = cv2.resize(frame_bgr, (TARGET_SIZE, TARGET_SIZE))
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frame_tensor = (
                        torch.from_numpy(frame_rgb.copy())
                        .permute(2, 0, 1).float() / 255.0
                    )
                    frame_buffer.append(frame_tensor)

                    if len(frame_buffer) >= BATCH_SIZE:
                        image_batch = (
                            torch.stack(frame_buffer)
                            .pin_memory()
                            .to(device, non_blocking=True)
                        )
                        torch.cuda.empty_cache()

                        with torch.no_grad(), torch.autocast(
                            device.type, dtype=dtype, enabled=device.type == "cuda"
                        ):
                            predictions = model.inference_streaming(
                                image_batch,
                                num_scale_frames=BATCH_SIZE,
                                keyframe_interval=1,
                                output_device=torch.device("cpu"),
                            )

                        total_processed += len(frame_buffer)
                        images_cpu = image_batch.to("cpu")
                        predictions_cpu, images_cpu = postprocess(predictions, images_cpu)

                        del image_batch, predictions
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

                        pts, cols = unproject_to_world(predictions_cpu, images_cpu)

                        if pts is not None and len(pts) > 0:
                            all_points = np.concatenate([all_points, pts], axis=0)
                            all_colors = np.concatenate([all_colors, cols], axis=0)

                            # Trim oldest points if over cap
                            if len(all_points) > MAX_POINTS:
                                all_points = all_points[-MAX_POINTS:]
                                all_colors = all_colors[-MAX_POINTS:]

                            with server.atomic():
                                pc_handle.points = all_points
                                pc_handle.colors = all_colors

                            print(
                                f"Frames: {total_processed:5d} | "
                                f"Points: {len(all_points):,} | "
                                f"World range X:[{all_points[:,0].min():.2f}, "
                                f"{all_points[:,0].max():.2f}] "
                                f"Y:[{all_points[:,1].min():.2f}, "
                                f"{all_points[:,1].max():.2f}] "
                                f"Z:[{all_points[:,2].min():.2f}, "
                                f"{all_points[:,2].max():.2f}]"
                            )
                        else:
                            print(f"Frames: {total_processed:5d} | No valid points this batch")

                        frame_buffer = []
            else:
                bytes_buffer = bytes_buffer[a:]

except KeyboardInterrupt:
    print(f"\nStopped. {len(all_points):,} points in final map.")