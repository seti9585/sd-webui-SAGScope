import gradio as gr
import torch

from modules import scripts

try:
    from backend.attention import attention_function as optimized_attention, get_attn_precision
    from backend.sampling.sampling_function import calc_cond_uncond_batch
except ModuleNotFoundError as exc:
    if exc.name != "backend":
        raise
    from ldm_patched.contrib.nodes_sag import attention_basic_with_sim, create_blur_map
    from ldm_patched.ldm.modules.attention import optimized_attention
    from ldm_patched.modules.samplers import calc_cond_batch
    NEO = False
else:
    NEO = True


def measured_attention(q, k, v, heads, attn_precision):
    if not NEO:
        return attention_basic_with_sim(q, k, v, heads=heads, attn_precision=attn_precision)
    batch, tokens, channels = q.shape
    width = channels // heads

    def split(tensor):
        return tensor.reshape(batch, tokens, heads, width).transpose(1, 2)

    query, key = split(q), split(k)
    if get_attn_precision(attn_precision, q.dtype) == torch.float32:
        query, key = query.float(), key.float()
    weights = ((query @ key.transpose(-1, -2)) * (width ** -0.5)).softmax(-1)
    output = weights.to(v.dtype) @ split(v)
    return output.transpose(1, 2).reshape_as(q), weights.flatten(0, 1)


def blur_selected(latent, scores, sigma):
    if not NEO:
        return create_blur_map(latent, scores, sigma)
    batch, channels, height, width = latent.shape
    tokens = scores.shape[-1]
    # Recover the middle-block grid, including odd input sizes.
    for stride in (1, 2, 4, 8, 16, 32):
        rows = (height + stride - 1) // stride
        cols = (width + stride - 1) // stride
        if rows * cols == tokens:
            break
    else:
        return None
    if scores.shape[0] % batch:
        return None
    mass = scores.unflatten(0, (batch, -1)).mean(1).sum(1)
    mask = (mass > 1).reshape(batch, 1, rows, cols)
    mask = torch.nn.functional.interpolate(mask.float(), size=(height, width)).bool()
    kernel = torch.softmax(-0.5 * (torch.arange(-4, 5).float() / sigma).square(), dim=0).to(latent)
    filters = torch.outer(kernel, kernel).expand(channels, 1, 9, 9)
    padded = torch.nn.functional.pad(latent, (4, 4, 4, 4), mode="reflect")
    blurred = torch.nn.functional.conv2d(padded, filters, groups=channels)
    return torch.where(mask, blurred, latent)


def sag_forward_options(model_options):
    wrapper = model_options.get("model_function_wrapper")
    if getattr(wrapper, "_sd_webui_chebycast_marker", None) != "sd_webui_chebycast_v1":
        return model_options

    # Keep wrappers installed before ChebyCast. The blurred input must run for real.
    options = model_options.copy()
    previous = getattr(wrapper, "_sd_webui_chebycast_prev", None)
    if previous is None:
        options.pop("model_function_wrapper")
    else:
        options["model_function_wrapper"] = previous
    return options


def patch_sag(unet, scale, blur_sigma, start, end, split_attention):
    transformer = unet.model_options.get("transformer_options", {})
    replacements = transformer.get("patches_replace", {}).get("attn1", {})
    if ("middle", 0, 0) in replacements or ("middle", 0) in replacements:
        raise ValueError("middle-block attention is already replaced. Disable built-in SAG or the conflicting extension.")

    model_sampling = unet.model.predictor if NEO else unet.model.model_sampling
    sigma_max = float(model_sampling.percent_to_sigma(start / 100)) if start else float("inf")
    sigma_min = float(model_sampling.percent_to_sigma(end / 100)) if end < 100 else 0.0
    bounded = start > 0 or end < 100
    patched = unet.clone()
    previous_calc = patched.model_options.get("sampler_calc_cond_batch_function")
    recording = False
    scores = None
    captures = 0

    def begin(x, uncond, timestep):
        nonlocal recording, scores, captures
        scores = None
        captures = 0
        recording = uncond is not None and min(x.shape[-2:]) > 4
        if recording and bounded:
            sigma = float(timestep.reshape(-1)[0])
            recording = sigma_min <= sigma <= sigma_max

    def pre_cfg(model, cond, uncond, x, timestep, options):
        begin(x, uncond, timestep)
        return model, cond, uncond, x, timestep, options

    def evaluate(args):
        nonlocal recording
        begin(args["input"], args["conds"][1], args["sigma"])
        try:
            if previous_calc is not None:
                return previous_calc(args)
            return calc_cond_batch(args["model"], args["conds"], args["input"], args["sigma"], args["model_options"])
        finally:
            recording = False

    def attention(q, k, v, extra_options):
        nonlocal scores, captures
        branches = extra_options["cond_or_uncond"]
        heads = extra_options["n_heads"]
        precision = extra_options.get("attn_precision")
        if not recording or 1 not in branches:
            return optimized_attention(q, k, v, heads=heads, attn_precision=precision)

        captures += branches.count(1)
        if captures != 1:
            # Multiple negative chunks cannot be paired with a single full-image mask.
            scores = None
            return optimized_attention(q, k, v, heads=heads, attn_precision=precision)

        index = branches.index(1)
        batch = q.shape[0] // len(branches)
        if split_attention and len(branches) > 1:
            first, last = index * batch, (index + 1) * batch
            negative, scores = measured_attention(
                q[first:last], k[first:last], v[first:last], heads=heads, attn_precision=precision
            )
            # Keep the original ordering around the one recorded chunk.
            pieces = []
            if first:
                pieces.append(optimized_attention(
                    q[:first], k[:first], v[:first], heads=heads, attn_precision=precision
                ))
            pieces.append(negative)
            if last < q.shape[0]:
                pieces.append(optimized_attention(
                    q[last:], k[last:], v[last:], heads=heads, attn_precision=precision
                ))
            return torch.cat(pieces, dim=0)

        out, probabilities = measured_attention(q, k, v, heads=heads, attn_precision=precision)
        count = heads * batch
        scores = probabilities[index * count:(index + 1) * count]
        return out

    def post_cfg(args):
        nonlocal scores, recording
        recording = False
        current_scores, scores = scores, None
        result = args["denoised"]
        if current_scores is None or args["uncond"] is None:
            return result

        original = args["uncond_denoised"]
        if original is None or min(original.shape[-2:]) <= 4:
            return result

        degraded = blur_selected(original, current_scores, blur_sigma)
        if degraded is None:
            return result
        degraded_noised = degraded + args["input"] - original
        options = sag_forward_options(args["model_options"])
        if NEO:
            _, result_from_blur = calc_cond_uncond_batch(
                args["model"], [], args["uncond"], degraded_noised, args["sigma"], options
            )
        else:
            result_from_blur, = calc_cond_batch(
                args["model"], [args["uncond"]], degraded_noised, args["sigma"], options
            )
        return result + (degraded - result_from_blur) * scale

    if NEO:
        patched.set_model_sampler_pre_cfg_function(pre_cfg)
    else:
        patched.set_model_sampler_calc_cond_batch_function(evaluate)
    patched.set_model_attn1_replace(attention, "middle", 0, 0)
    patched.set_model_sampler_post_cfg_function(post_cfg, disable_cfg1_optimization=True)
    return patched


class Script(scripts.Script):
    sorting_priority = 20

    def title(self):
        return "SAG Scope"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion(self.title(), open=False):
            enabled = gr.Checkbox(label="Enabled", value=False)
            scale = gr.Slider(-2, 5, value=0.5, step=0.01, label="Scale")
            blur = gr.Slider(0.01, 10, value=2.0, step=0.01, label="Blur sigma")
            start = gr.Slider(0, 100, value=0, step=1, label="Start (% of model noise schedule)")
            end = gr.Slider(0, 100, value=100, step=1, label="End (% of model noise schedule)")
            phase = gr.Dropdown(
                ["Both", "First pass only", "Hires only"], value="Both", label="Apply to"
            )
            split = gr.Checkbox(label="Use optimized attention for the positive branch", value=False)
        self.infotext_fields = [
            (enabled, lambda params: params.get("SAG Scope") in (True, "True")),
            (scale, "SAG Scope Scale"),
            (blur, "SAG Scope Blur Sigma"),
            (start, "SAG Scope Start"),
            (end, "SAG Scope End"),
            (phase, "SAG Scope Apply To"),
            (split, "SAG Scope Optimized Positive Attention"),
        ]
        return [enabled, scale, blur, start, end, phase, split]

    def process_before_every_sampling(self, p, enabled, scale, blur, start, end, phase, split, **kwargs):
        if not enabled or scale == 0 or start == end:
            return
        if (p.is_hr_pass and phase == "First pass only") or (not p.is_hr_pass and phase == "Hires only"):
            return
        if start > end or blur <= 0:
            print("[SAG Scope] Skipped: Start must be below End and Blur sigma must be positive.")
            return

        unet = p.sd_model.forge_objects.unet
        diffusion_model = getattr(unet.model, "diffusion_model", None)
        if getattr(diffusion_model, "middle_block", None) is None:
            print("[SAG Scope] Skipped: this model does not expose a U-Net middle block.")
            return
        try:
            patched = patch_sag(unet, scale, blur, start, end, split)
        except ValueError as error:
            print(f"[SAG Scope] Skipped: {error}")
            return

        p.sd_model.forge_objects.unet = patched
        p.extra_generation_params.update({
            "SAG Scope": True,
            "SAG Scope Scale": scale,
            "SAG Scope Blur Sigma": blur,
            "SAG Scope Start": start,
            "SAG Scope End": end,
            "SAG Scope Apply To": phase,
            "SAG Scope Optimized Positive Attention": split,
        })
