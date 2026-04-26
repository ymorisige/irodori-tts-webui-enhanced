#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download

# --- soundfileのインポートとチェック ---
try:
    import soundfile as sf
except ImportError:
    sf = None
    print("--- [SYSTEM CHECK] ---")
    print("Warning: 'soundfile' library not found. WAV merging will be skipped.")
    print("Please install it using: uv pip install soundfile")
    print("----------------------\n")


from irodori_tts.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    clear_cached_runtime,
    default_runtime_device,
    get_cached_runtime,
    list_available_runtime_devices,
    list_available_runtime_precisions,
    save_wav,
)

FIXED_SECONDS = 30.0
MAX_GRADIO_CANDIDATES = 32
GRADIO_AUDIO_COLS_PER_ROW = 8


def _default_checkpoint() -> str:
    candidates = sorted(
        [
            *Path(".").glob("**/checkpoint_*.pt"),
            *Path(".").glob("**/checkpoint_*.safetensors"),
        ]
    )
    if not candidates:
        return "Aratako/Irodori-TTS-500M-v2"
    return str(candidates[-1])


def _default_model_device() -> str:
    return default_runtime_device()


def _default_codec_device() -> str:
    return default_runtime_device()


def _precision_choices_for_device(device: str) -> list[str]:
    return list_available_runtime_precisions(device)


def _on_model_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])


def _on_codec_device_change(device: str) -> gr.Dropdown:
    choices = _precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])


def _parse_optional_float(raw: str | None, label: str) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none":
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a float or blank.") from exc


def _parse_optional_int(raw: str | None, label: str) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() == "none":
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an int or blank.") from exc


def _format_timings(stage_timings: list[tuple[str, float]], total_to_decode: float) -> str:
    lines = [
        "[timing] ---- request ----",
        *[f"[timing] {name}: {sec * 1000.0:.1f} ms" for name, sec in stage_timings],
        f"[timing] total_to_decode: {total_to_decode:.3f} s",
    ]
    return "\n".join(lines)


def _resolve_ref_wav(uploaded_audio: str | None) -> str | None:
    if uploaded_audio is not None and str(uploaded_audio).strip() != "":
        return str(uploaded_audio)
    return None


def _resolve_checkpoint_path(raw_checkpoint: str) -> str:
    checkpoint = str(raw_checkpoint).strip()
    if checkpoint == "":
        raise ValueError("checkpoint is required.")

    suffix = Path(checkpoint).suffix.lower()
    if suffix in {".pt", ".safetensors"}:
        return checkpoint

    resolved = hf_hub_download(repo_id=checkpoint, filename="model.safetensors")
    print(f"[gradio] checkpoint: hf://{checkpoint} -> {resolved}", flush=True)
    return str(resolved)


def _build_runtime_key(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
    enable_watermark: bool,
) -> RuntimeKey:
    checkpoint_path = _resolve_checkpoint_path(checkpoint)
    return RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=str(model_device),
        codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision=str(model_precision),
        codec_device=str(codec_device),
        codec_precision=str(codec_precision),
        enable_watermark=bool(enable_watermark),
        compile_model=False,
        compile_dynamic=False,
    )


def _load_model(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
    enable_watermark: bool,
) -> str:
    runtime_key = _build_runtime_key(
        checkpoint=checkpoint,
        model_device=model_device,
        model_precision=model_precision,
        codec_device=codec_device,
        codec_precision=codec_precision,
        enable_watermark=enable_watermark,
    )
    _, reloaded = get_cached_runtime(runtime_key)
    if reloaded:
        status = "loaded model into memory"
    else:
        status = "model already loaded; reused existing runtime"
    return (
        f"{status}\n"
        f"checkpoint: {runtime_key.checkpoint}\n"
        f"model_device: {runtime_key.model_device}\n"
        f"model_precision: {runtime_key.model_precision}\n"
        f"codec_device: {runtime_key.codec_device}\n"
        f"codec_precision: {runtime_key.codec_precision}"
    )


def _remove_emojis(text: str) -> str:
    """テキストから既存の絵文字を削除する（日本語の句読点は保護）"""
    return re.sub(r'[\U00010000-\U0010ffff]', '', text)


# --- 外部ライブラリ非依存のGemini連携機能 ---
def _add_emojis_with_gemini(api_key: str, text: str) -> str:
    """Gemini 2.5 Flash APIを直接叩いて絵文字を付与する（google-generativeai不要）"""
    if not api_key:
        gr.Warning("LLM SettingsでAPIキーの入力が必要です。")
        return text
        
    if not text.strip():
        return text
    
    cleaned_text = _remove_emojis(text)
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    
    # ★ プロンプトを高度化（役割定義、配置ルール、具体例の追加）
    prompt_text = (
        "あなたはプロの音響監督であり、声優への演技指導を行う専門家です。\n"
        "以下のテキストの各行に、Irodori-TTS（音声合成）の感情や発声スタイルを制御するための絵文字を追加してください。\n\n"
        "【厳守事項】\n"
        "1. 元の言葉、句読点、改行の位置、全体の行数は一切変更しないでください。\n"
        "2. 以下の【使用可能な絵文字リスト】にある絵文字「のみ」を使用してください。天気や顔文字などリスト外の絵文字はシステムエラーになるため絶対に使用禁止です。\n"
        "3. 絵文字は「声のトーンの変化」や「息継ぎ（間）」を表す制御記号として扱います。文末、句読点の後、意味の切れ目などに配置してください。\n"
        "4. 過剰な装飾は不自然な音声になります。1文につき絵文字は最大でも1〜3個程度に留め、平坦な文章（ニュース等）には無理に感情の絵文字を入れず「⏸️(間)」や「😮‍💨(息継ぎ)」のみを使用してください。\n\n"
        "【使用可能な絵文字リスト】\n"
        "👂(囁き/耳元の音)、😮‍💨(吐息/溜息/寝息)、⏸️(間/沈黙)、🤭(笑い/くすくす)、🥵(喘ぎ/うめき声)、📢(エコー/リバーブ)、"
        "😏(からかう/甘える)、🥺(声を震わせる/自信なげ)、🌬️(息切れ/荒い息遣い)、😮(息をのむ)、👅(舐める音/咀嚼音/水音)、"
        "💋(リップノイズ)、🫶(優しく)、😭(嗚咽/泣き声/悲しみ)、😱(悲鳴/絶叫)、😪(眠そう/気だるげ)、⏩(早口/急いで)、"
        "📞(電話越し/スピーカー越し)、🐢(ゆっくりと)、🥤(唾を飲み込む音)、🤧(咳き込み/くしゃみ/咳払い)、😒(舌打ち)、"
        "😰(慌てて/動揺/緊張/どもり)、😆(喜び)、😠(怒り/不満)、😲(驚き/感嘆)、🥱(あくび)、😖(苦しげに)、😟(心配そうに)、"
        "🫣(恥ずかしそうに/照れながら)、🙄(呆れたように)、😊(楽しげに/嬉しそうに)、👌(相槌/頷く音)\n\n"
        "【出力例（必ずこのテイストに従うこと）】\n"
        "入力：今日26日は、前線や低気圧の影響で西から雨の範囲が広がり、九州や四国などで局地的に激しい雨が降るでしょう。\n"
        "出力：今日26日は、⏸️前線や低気圧の影響で西から雨の範囲が広がり、⏸️九州や四国などで局地的に激しい雨が降るでしょう。😮‍💨\n\n"
        "入力：ちょっと待ってよ！なんでそんなこと言うの？私、信じてたのに…\n"
        "出力：ちょっと待ってよ！😲なんでそんなこと言うの？😠私、信じてたのに…😭\n\n"
        "入力：あのね、私、ずっと前からあなたのことが……\n"
        "出力：あのね、⏸️私、🫣ずっと前からあなたのことが……🥺\n\n"
        f"テキスト:\n{cleaned_text}"
    )
    
    # ★ APIの「Temperature（温度）」を下げて、出力のブレを抑える
    payload = {
        "contents": [{
            "parts": [{"text": prompt_text}]
        }],
        "generationConfig": {
            "temperature": 0.4  # デフォルトより低く設定し、指示への忠実度を上げる
        }
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result['candidates'][0]['content']['parts'][0]['text'].strip()
            
    except urllib.error.HTTPError as e:
        error_msg = e.read().decode('utf-8')
        gr.Warning(f"Gemini APIエラー ({e.code}): 通信に失敗しました。")
        print(f"[Gemini API Error] {error_msg}")
        return text
        
    except Exception as e:
        gr.Warning(f"通信エラー: {str(e)}")
        return text
def _run_generation(
    checkpoint: str,
    model_device: str,
    model_precision: str,
    codec_device: str,
    codec_precision: str,
    enable_watermark: bool,
    text: str,
    uploaded_audio: str | None,
    num_steps: int,
    num_candidates: int,
    seed_raw: str,
    cfg_guidance_mode: str,
    cfg_scale_text: float,
    cfg_scale_speaker: float,
    cfg_scale_raw: str,
    cfg_min_t: float,
    cfg_max_t: float,
    context_kv_cache: bool,
    truncation_factor_raw: str,
    rescale_k_raw: str,
    rescale_sigma_raw: str,
    speaker_kv_scale_raw: str,
    speaker_kv_min_t_raw: str,
    speaker_kv_max_layers_raw: str,
) -> tuple[object, ...]:
    def stdout_log(msg: str) -> None:
        print(msg, flush=True)

    runtime_key = _build_runtime_key(
        checkpoint=checkpoint,
        model_device=model_device,
        model_precision=model_precision,
        codec_device=codec_device,
        codec_precision=codec_precision,
        enable_watermark=enable_watermark,
    )

    input_texts = [t.strip() for t in text.split('\n') if t.strip()]
    if not input_texts:
        raise ValueError("Text input is empty.")

    requested_candidates = int(num_candidates)
    if requested_candidates <= 0:
        raise ValueError("num_candidates must be >= 1.")
    if requested_candidates > MAX_GRADIO_CANDIDATES:
        raise ValueError(f"num_candidates must be <= {MAX_GRADIO_CANDIDATES}.")

    cfg_scale = _parse_optional_float(cfg_scale_raw, "cfg_scale")
    truncation_factor = _parse_optional_float(truncation_factor_raw, "truncation_factor")
    rescale_k = _parse_optional_float(rescale_k_raw, "rescale_k")
    rescale_sigma = _parse_optional_float(rescale_sigma_raw, "rescale_sigma")
    speaker_kv_scale = _parse_optional_float(speaker_kv_scale_raw, "speaker_kv_scale")
    speaker_kv_min_t = _parse_optional_float(speaker_kv_min_t_raw, "speaker_kv_min_t")
    speaker_kv_max_layers = _parse_optional_int(speaker_kv_max_layers_raw, "speaker_kv_max_layers")
    seed = _parse_optional_int(seed_raw, "seed")

    ref_wav = _resolve_ref_wav(uploaded_audio=uploaded_audio)
    no_ref = ref_wav is None
    ref_normalize_db = -16.0
    ref_ensure_max = True

    runtime, reloaded = get_cached_runtime(runtime_key)
    stdout_log(f"[gradio] runtime: {'reloaded' if reloaded else 'reused'}")

    all_results: list[SamplingRequest] = []
    for text_item in input_texts:
        req = SamplingRequest(
            text=str(text_item),
            ref_wav=ref_wav,
            ref_latent=None,
            no_ref=bool(no_ref),
            ref_normalize_db=ref_normalize_db,
            ref_ensure_max=bool(ref_ensure_max),
            num_candidates=requested_candidates,
            decode_mode="sequential",
            seconds=FIXED_SECONDS,
            max_ref_seconds=30.0,
            max_text_len=None,
            num_steps=int(num_steps),
            seed=None if seed is None else int(seed),
            cfg_guidance_mode=str(cfg_guidance_mode),
            cfg_scale_text=float(cfg_scale_text),
            cfg_scale_speaker=float(cfg_scale_speaker),
            cfg_scale=cfg_scale,
            cfg_min_t=float(cfg_min_t),
            cfg_max_t=float(cfg_max_t),
            truncation_factor=truncation_factor,
            rescale_k=rescale_k,
            rescale_sigma=rescale_sigma,
            context_kv_cache=bool(context_kv_cache),
            speaker_kv_scale=speaker_kv_scale,
            speaker_kv_min_t=speaker_kv_min_t,
            speaker_kv_max_layers=speaker_kv_max_layers,
            trim_tail=True,
        )
        all_results.append(req)

    final_result = None
    for req in all_results:
        single_result = runtime.synthesize(req, log_fn=stdout_log)
        if final_result is None:
            final_result = single_result
        else:
            final_result.audios.extend(single_result.audios)
            final_result.messages.extend(single_result.messages)
            final_result.stage_timings.extend(single_result.stage_timings)

    result = final_result
    out_dir = Path("gradio_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    all_out_paths: list[str] = []
    for i, audio in enumerate(result.audios, start=1):
        out_path = save_wav(
            out_dir / f"irodori_{stamp}_{i:03d}.wav",
            audio.float(),
            result.sample_rate,
        )
        all_out_paths.append(str(out_path))

    merged_wav_path = None
    if sf and all_out_paths:
        print("\n[WAV Merger] --- STARTING MERGE PROCESS ---")
        try:
            audio_data_list = []
            for path in all_out_paths:
                data, sr = sf.read(path) 
                audio_data_list.append(data)
            
            merged_data = np.concatenate(audio_data_list)
            output_filename = f"irodori_{stamp}_MERGED.wav"
            merged_path = out_dir / output_filename
            sf.write(merged_path, merged_data, result.sample_rate)
            merged_wav_path = str(merged_path)
            print(f"[WAV Merger] SUCCESS: Successfully merged {len(all_out_paths)} files into: {output_filename}")
        except Exception as e:
            print(f"[WAV Merger ERROR] FAILED during merge process. Error details: {e}")

    runtime_msg = "runtime: reloaded" if reloaded else "runtime: reused"
    detail_lines = [
        f"[Summary] {len(input_texts)} input lines processed.",
        f"{runtime_msg}",
        f"Total Candidates Generated: {len(result.audios)}",
        *[f"Input Line {idx+1} ({input_texts[idx]}): " for idx in range(len(input_texts))],
        *[f"  -> Saved Candidate {k+1}: {path}" for k, path in enumerate(all_out_paths)],
    ]
    
    if merged_wav_path:
        detail_lines.append(f"=========================================")
        detail_lines.append(f"[MERGED] All audio files successfully combined into one file!")
        detail_lines.append(f"Path: {merged_wav_path}")
    elif not sf and len(all_out_paths) > 1:
        detail_lines.append(f"=========================================")
        detail_lines.append(f"⚠️ [WARNING] soundfile がインストールされていないため、WAVファイルの自動結合をスキップしました。")
        detail_lines.append(f"結合機能を利用するには、環境で以下を実行して再起動してください:")
        detail_lines.append(f"  uv pip install soundfile")

    detail_text = "\n".join(detail_lines)
    timing_text = _format_timings(result.stage_timings, result.total_to_decode)
    stdout_log(f"[gradio] saved {len(all_out_paths)} candidates across all inputs")

    audio_updates = []
    for i in range(MAX_GRADIO_CANDIDATES):
        if i < len(all_out_paths):
            audio_updates.append(gr.update(value=all_out_paths[i], visible=True))
        else:
            audio_updates.append(gr.update(value=None, visible=False))
            
    merged_update = gr.update(value=merged_wav_path, visible=True) if merged_wav_path else gr.update(visible=False)

    return (*audio_updates, merged_update, detail_text, timing_text)


def _clear_runtime_cache() -> str:
    clear_cached_runtime()
    return "cleared loaded model from memory"


def build_ui() -> gr.Blocks:
    default_checkpoint = _default_checkpoint()
    default_model_device = _default_model_device()
    default_codec_device = _default_codec_device()
    device_choices = list_available_runtime_devices()
    model_precision_choices = _precision_choices_for_device(default_model_device)
    codec_precision_choices = _precision_choices_for_device(default_codec_device)

    with gr.Blocks(title="Irodori-TTS Gradio") as demo:
        gr.Markdown("# Irodori-TTS Inference (Cached Runtime)")
        gr.Markdown("**機能:** テキスト入力欄に複数行で入力すると、各行が独立した生成リクエストとして連続実行されます。")

        with gr.Accordion("LLM Settings (Emoji Support)", open=False):
            gemini_api_key = gr.Textbox(
                label="Gemini API Key",
                placeholder="Google AI Studioで取得したAPIキーを入力してください",
                type="password",
                info="セッション中のみ有効です。キーはサーバーに保存されません。"
            )

        with gr.Row():
            checkpoint = gr.Textbox(label="Checkpoint (.pt/.safetensors or HF repo id)", value=default_checkpoint, scale=4)
            model_device = gr.Dropdown(label="Model Device", choices=device_choices, value=default_model_device, scale=1)
            model_precision = gr.Dropdown(label="Model Precision", choices=model_precision_choices, value=model_precision_choices[0], scale=1)
            codec_device = gr.Dropdown(label="Codec Device", choices=device_choices, value=default_codec_device, scale=1)
            codec_precision = gr.Dropdown(label="Codec Precision", choices=codec_precision_choices, value=codec_precision_choices[0], scale=1)
            enable_watermark = gr.State(False)

        with gr.Row():
            load_model_btn = gr.Button("Load Model")
            clear_cache_btn = gr.Button("Unload Model")
            clear_cache_msg = gr.Textbox(label="Model Status", interactive=False)

        text = gr.Textbox(label="Text (Enter one sentence/phrase per line)", lines=8)
        
        add_emoji_btn = gr.Button("✨ Add Emojis with Gemini", variant="secondary")
        
        uploaded_audio = gr.Audio(label="Reference Audio Upload (optional)", type="filepath")

        with gr.Accordion("Sampling", open=True):
            with gr.Row():
                num_steps = gr.Slider(label="Num Steps", minimum=1, maximum=120, value=40, step=1)
                num_candidates = gr.Slider(label="Num Candidates (Per Line)", minimum=1, maximum=MAX_GRADIO_CANDIDATES, value=1, step=1)
                seed_raw = gr.Textbox(label="Seed (blank=random)", value="")
            with gr.Row():
                cfg_guidance_mode = gr.Dropdown(label="CFG Guidance Mode", choices=["independent", "joint", "alternating"], value="independent")
                cfg_scale_text = gr.Slider(label="CFG Scale Text", minimum=0.0, maximum=10.0, value=3.0, step=0.1)
                cfg_scale_speaker = gr.Slider(label="CFG Scale Speaker", minimum=0.0, maximum=10.0, value=5.0, step=0.1)

        with gr.Accordion("Advanced (Optional)", open=False):
            cfg_scale_raw = gr.Textbox(label="CFG Scale Override", value="")
            with gr.Row():
                cfg_min_t = gr.Number(label="CFG Min t", value=0.5)
                cfg_max_t = gr.Number(label="CFG Max t", value=1.0)
                context_kv_cache = gr.Checkbox(label="Context KV Cache", value=True)
            with gr.Row():
                truncation_factor_raw = gr.Textbox(label="Truncation Factor", value="")
                rescale_k_raw = gr.Textbox(label="Rescale k", value="")
                rescale_sigma_raw = gr.Textbox(label="Rescale sigma", value="")
            with gr.Row():
                speaker_kv_scale_raw = gr.Textbox(label="Speaker KV Scale", value="")
                speaker_kv_min_t_raw = gr.Textbox(label="Speaker KV Min t", value="0.9")
                speaker_kv_max_layers_raw = gr.Textbox(label="Speaker KV Max Layers", value="")

        generate_btn = gr.Button("Generate", variant="primary")

        out_audios: list[gr.Audio] = []
        num_rows = (MAX_GRADIO_CANDIDATES + GRADIO_AUDIO_COLS_PER_ROW - 1) // GRADIO_AUDIO_COLS_PER_ROW
        with gr.Column():
            for row_idx in range(num_rows):
                with gr.Row():
                    for col_idx in range(GRADIO_AUDIO_COLS_PER_ROW):
                        i = row_idx * GRADIO_AUDIO_COLS_PER_ROW + col_idx
                        if i >= MAX_GRADIO_CANDIDATES:
                            break
                        out_audios.append(
                            gr.Audio(label=f"Generated Audio {i + 1}", type="filepath", interactive=False, visible=(i == 0), min_width=160)
                        )

        merged_audio = gr.Audio(label="Merged Audio (All Lines Combined)", type="filepath", interactive=False, visible=False)

        out_log = gr.Textbox(label="Run Log", lines=8)
        out_timing = gr.Textbox(label="Timing", lines=8)

        add_emoji_btn.click(
            _add_emojis_with_gemini,
            inputs=[gemini_api_key, text],
            outputs=[text]
        )

        generate_btn.click(
            _run_generation,
            inputs=[
                checkpoint, model_device, model_precision, codec_device, codec_precision,
                enable_watermark, text, uploaded_audio, num_steps, num_candidates, seed_raw,
                cfg_guidance_mode, cfg_scale_text, cfg_scale_speaker, cfg_scale_raw,
                cfg_min_t, cfg_max_t, context_kv_cache, truncation_factor_raw,
                rescale_k_raw, rescale_sigma_raw, speaker_kv_scale_raw,
                speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
            ],
            outputs=[*out_audios, merged_audio, out_log, out_timing],
        )
        
        model_device.change(_on_model_device_change, inputs=[model_device], outputs=[model_precision])
        codec_device.change(_on_codec_device_change, inputs=[codec_device], outputs=[codec_precision])
        load_model_btn.click(_load_model, inputs=[checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark], outputs=[clear_cache_msg])
        clear_cache_btn.click(_clear_runtime_cache, outputs=[clear_cache_msg])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio app for Irodori-TTS with cached runtime.")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
    )


if __name__ == "__main__":
    main()