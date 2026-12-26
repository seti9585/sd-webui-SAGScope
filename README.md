# sd-webui-SAGScope

**EN** | [日本語](#日本語)

Self-Attention Guidance (SAG) for Forge Neo and reForge with control over the noise range
and sampling pass. SAG uses a second U-Net evaluation to measure the effect
of blurring regions highlighted by self-attention. Outside the selected
range, SAG skips attention recording and the extra evaluation.

## Installation

1. Copy this folder to the WebUI's `extensions` directory and restart the WebUI.
   No additional Python packages are required.
2. Open **SAG Scope** in txt2img or img2img. If installed, disable **SelfAttentionGuidance
   Integrated** before enabling SAG Scope.

## Settings

- **Scale / Blur sigma** control guidance strength and blur. Defaults are
  `0.5` and `2.0`.
- **Start / End** select a range on the model's noise schedule. `0` to `100`
  covers the full range. An equal start and end disables SAG. These values
  describe model noise, so the share of evaluations inside the range can vary
  with the scheduler, sampler, and denoising strength.
- **Apply to** selects both passes, the first pass only, or the Hires.fix
  pass only. First pass includes ordinary img2img.
- **Use optimized attention for the positive branch** is optional. It can
  change numerical results. Leave it off for comparison with integrated SAG.

Use a U-Net with middle-block self-attention. When it can identify ChebyCast's
outer model wrapper, the extra SAG evaluation bypasses that wrapper and
retains the wrapper beneath it. If a model evaluation produces no fresh
negative attention or multiple negative attention chunks, SAG skips the
correction for that evaluation. CFG 1 keeps the negative branch available on
passes where SAG Scope is enabled. Live generation performance, image
quality, and extension combinations still need testing.

## 日本語

Forge Neo / reForge用のSelf-Attention Guidance（SAG）拡張です。自己Attentionが注目した部分を
ぼかしてU-Netで再評価し、その差を生成に反映します。指定範囲の外ではAttentionの
記録と追加評価を省きます。

### インストール

1. このフォルダをWebUIの `extensions` にコピーし、WebUIを再起動します。
   Pythonライブラリの追加インストールは不要です。
2. txt2imgまたはimg2imgの **SAG Scope** を開きます。組み込みの
   **SelfAttentionGuidance Integrated** がある場合はオフにしてから有効にします。

### 設定

- **Scale / Blur sigma** は補正の強さとぼかし量です。初期値は `0.5` と `2.0` です。
- **Start / End** はモデルのノイズスケジュール上の適用範囲です。`0` から `100` は
  全範囲、同じ値にすると無効です。範囲内に入るモデル評価の割合は、スケジューラー、
  サンプラー、Denoising strengthによって変わります。
- **Apply to** は両方、初回のみ、Hires.fixのみを選びます。通常のimg2imgは初回に含まれます。
- **Use optimized attention for the positive branch** は任意です。
  計算結果に差が出る場合があるため、組み込みSAGと比較するときはオフにします。

中央ブロックに自己Attentionを持つU-Netが対象です。ChebyCastが最外側のモデル処理として検出できるときは、
SAG用の追加評価だけChebyCastの予測を通さず、内側にある処理は引き継ぎます。
その評価で新しいネガティブ側Attentionが得られない場合や、複数のネガティブ側分割を
検出した場合はSAG補正を省きます。SAG Scopeが有効なパスではCFG 1でもネガティブ側の
評価を維持します。実生成での速度、画質、他拡張との組み合わせは未検証です。

## License, acknowledgments and references / ライセンス・謝辞・典拠

On reForge, SAG Scope calls the installed SAG helpers. On Forge Neo, it
records middle-block attention and applies a masked Gaussian blur through
PyTorch. The host provides the extra U-Net evaluation in both cases.
No ComfyUI installation is required.

reForgeでは内蔵のSAG計算を呼び出し、Forge NeoではPyTorchで注意マップと
ぼかしを計算します。いずれもComfyUIの別途導入は不要です。

- [Hong et al., Improving Sample Quality of Diffusion Models Using Self-Attention Guidance](https://arxiv.org/abs/2210.00939)
- [Authors' implementation](https://github.com/cvlab-kaist/Self-Attention-Guidance)
- [ComfyUI SAG implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_sag.py)
