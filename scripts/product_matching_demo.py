"""Find and compare multimodal product matches."""
import argparse
import random
from base64 import b64encode
from hashlib import file_digest, sha256
from html import escape
from pathlib import Path
from urllib.parse import quote
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import gradio as gr
import torch
from PIL import Image, ImageChops

from listing_check import IMAGE_ROOT, MAX_IMAGE_PIXELS, MAX_TITLE, ListingCheck
from evaluate_pretrained_recall import CATEGORY_MODEL
from listing_milvus import MilvusGallery

FULL = "全库召回"
CATEGORY = "按预测类目召回"
RANDOM_SAMPLE_SIZE = 8
HERO_IMAGE = Path(__file__).with_name("assets") / "matching-hero.webp"
STAGES = ("预测类目", "图文召回", "同款精判")

COMPARE = "对比两种召回"
CANDIDATE_HEADERS = ["精判排名", "商品标题", "刊登 ID", "召回排名", "召回分数", "精判分数", "阈值判定"]
EXAMPLES = {
    "Nivea 洁面泡沫 100 mL": "train_3416466458",
    "SanDisk Ultra Flair 128 GB": "train_2039812806",
    "NERF 玩具发射器 · 两路差异": "train_2923100991",
    "Ma Glow 护肤品 · 易混候选": "train_3264403685",
    "HDMI 转 AV": "train_2389905369",
    "遇水显花折叠伞": "train_2512228881",
}
CSS = """
.gradio-container {
  width: 100% !important;
  max-width: 1320px !important;
  min-width: 0 !important;
  box-sizing: border-box;
  margin: auto;
  padding: clamp(14px, 3vw, 36px) !important;
  background: #f8f5ff;
  color: #241a39;
  --body-text-color: #241a39;
  --body-text-color-subdued: #5b4677;
  --block-background-fill: #fff;
  --block-label-text-color: #3b285d;
  --input-background-fill: #f8f3ff;
  --input-border-color: #d3c1ef;
  --background-fill-primary: #fff;
  --background-fill-secondary: #f3ebff;
  --border-color-primary: #dfd1f5;
  font-family: "DM Sans", "PingFang SC", "Microsoft YaHei", sans-serif;
}
.match-cover {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  padding: clamp(24px, 5vw, 54px);
  min-height: 200px;
  border: 2px solid #241a39;
  border-radius: 24px;
  background: linear-gradient(122deg, #241a39 0%, #3e2868 68%, #623b9a 100%);
  box-shadow: 5px 5px 0 #b49af2;
  color: #fff;
}
.match-cover::after {
  content: "";
  position: absolute;
  z-index: -1;
  inset: 0 0 0 45%;
  background: var(--hero-art) right 38% / cover no-repeat;
  mask-image: linear-gradient(to right, transparent, #000 45%);
}
.match-cover h1 { color: #fff; position: relative; margin: 0; font-size: clamp(26px, 4vw, 48px); letter-spacing: .04em; line-height: 1.15; }
.match-cover p { margin: 12px 0 0; color: #ede2ff; font-size: 15px; }
#matching-workbench { gap: 20px; align-items: flex-start; margin-top: 12px; }
#matching-input, #matching-results {
  padding: clamp(12px, 2vw, 22px); background: #fff;
  border: 1px solid #ded2f2; border-radius: 18px; min-width: min(100%, 330px) !important;
}
#matching-results { gap: 13px; background: linear-gradient(155deg, #fff 62%, #f7efff); }
#matching-results .match-inline { padding: 0; }
.match-section-header {
  display: flex; align-items: baseline; justify-content: space-between; gap: 8px;
  flex-wrap: wrap; margin: 0 0 8px;
}
.match-section-header h2 { margin: 0; color: #372254; font-size: 18px; }
.match-section-header small { color: #5e477b; font-size: 12px; font-variant-numeric: tabular-nums; }
.match-recall-meta { margin: 0 0 9px; color: #58436f; font-size: 13px; overflow-wrap: anywhere; }
.match-recall-routes { display: grid; gap: 8px; }
.match-recall-route {
  padding: 10px 12px; border: 1px solid #d8c7f1; border-radius: 11px; background: #faf5ff;
  color: #2b1d40;
}
.match-recall-route h3 {
  margin: 0 0 6px; font-size: 13px; font-weight: 750; color: #4b2e74;
}
.match-metrics { display: grid; grid-template-columns: 1.12fr 1fr 1.25fr; gap: 6px; margin: 0; }
.match-metrics div + div { padding-left: 8px; border-left: 1px solid #dfd1ef; }
.match-metrics dt { color: #614b7c; font-size: 11px; margin: 0; }
.match-metrics dd {
  margin: 2px 0 0; color: #2b1d40; font-size: clamp(14px, 2vw, 20px); font-weight: 750;
  font-variant-numeric: tabular-nums;
}
#query-photo img { object-fit: contain; }
#match-run { background: #6940ae; color: #fff; border: 2px solid #362550; box-shadow: 3px 3px 0 #362550; }
.match-stages { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.match-stage { padding: .65rem; border-radius: 10px; background: #f8f4ff; color: #372653;
  border: 1px solid #e4d8fb; border-bottom: 3px solid #c3afe5; }
.match-stage strong, .match-stage small { color: #372653; }
.match-stage small { display: block; font-size: .75rem; }
.match-stage.is-active { background: #fff2d1; border-bottom-color: #ad6808; }
.match-stage.is-done { background: #ede3ff; border-bottom-color: #7950bc; }
.match-verdicts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr)); gap: 14px; padding: 1px 4px 5px 1px; }
.match-verdict { padding: 14px 15px; border: 2px solid #7552ac; border-radius: 11px;
  background: linear-gradient(150deg, #fcf9ff, #eee2ff); color: #271b3e;
  box-shadow: 3px 4px 0 #d9c5f7; }
.match-verdict.is-empty { background: #fff7e4; border-color: #a26b2f; box-shadow: 3px 4px 0 #f0dcae; }
.match-verdict small { display: inline-block; padding: 2px 8px; border: 1px solid currentColor;
  border-radius: 5px; color: #563584; font-weight: 700; }
.match-verdict.is-empty small { color: #78501d; }
.match-verdict strong { display: block; color: #271b3e; font-size: 18px; margin: 8px 0 4px; }
.match-verdict .match-candidate {
  display: flex; align-items: center; gap: 10px; margin-top: 10px; padding-top: 9px;
  border-top: 1px dashed #ad98c9;
}
.match-candidate img {
  width: 64px; height: 64px; flex: 0 0 64px; object-fit: contain; display: block;
  border: 1px solid #d4c0ed; border-radius: 7px; background: #fff;
}
.match-candidate p { min-width: 0; }
#query-photo [data-testid="block-label"], .match-cards [data-testid="block-label"] {
  color: #392555 !important; background: #f2eaff !important;
}
#query-photo [data-testid="block-label"] *, .match-cards [data-testid="block-label"] * { color: inherit !important; }
.match-verdict p { margin: 0; overflow-wrap: anywhere; }
.match-verdict-note { color: #504166; font-size: 13px; margin: 6px 0 0; }
.match-route, .match-route > div, .match-cards, .match-table { min-width: 0 !important; max-width: 100%; }
.match-route button.label-wrap { padding: 8px 12px; background: #f2eaff; border-radius: 9px; }
.match-route button.label-wrap, .match-route button.label-wrap * { color: #392555 !important; }
.match-route button.label-wrap:hover { background: #e8d9ff; }
.match-table { overflow-x: auto; color: #281c3a !important; background: #fff; }
.match-table .label-wrap, .match-table [data-testid="block-label"] {
  color: #392555 !important; background: #f2eaff !important;
}
.match-table :is(table, [role="grid"], [role="row"], [role="gridcell"], td) {
  color: #281c3a !important; background: #fff !important; border-color: #e5dbf2 !important;
}
.match-table :is(th, [role="columnheader"]) {
  color: #392555 !important; background: #f2eaff !important; border-color: #d8c6ee !important;
}
.match-table :is(th, td, [role="gridcell"], [role="columnheader"]) :is(button, span, div) {
  color: inherit !important;
}
.match-table :is(th, td) svg { color: #61467f !important; }
.match-cards .grid-container { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; }
@media (max-width: 600px) {
  .match-cards .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  .match-stage { padding: .4rem; font-size: 12px; }
  .match-cover::after { inset: 0 0 0 38%; opacity: .48; }
  .match-cover p { max-width: 24ch; }
}
"""


class TitleClassifier:
    def __init__(self, device, dtype):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(CATEGORY_MODEL, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            CATEGORY_MODEL, torch_dtype=dtype, attn_implementation="sdpa",
            reference_compile=False, local_files_only=True,
        ).to(device).eval()
        self.labels = self.model.config.id2label
        self.ids_by_label = self.model.config.label2id
        digest = sha256(f"max_length=64:{dtype}".encode())
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            with (CATEGORY_MODEL / name).open("rb") as handle:
                digest.update(file_digest(handle, "sha256").digest())
        self.identity = digest.hexdigest()

    def logits(self, titles):
        inputs = self.tokenizer(titles, padding=True, truncation=True, max_length=64,
                                return_tensors="pt").to(self.device)
        return self.model(**inputs).logits.float()

    @torch.inference_mode()
    def predict(self, title):
        scores = self.logits([title])[0].softmax(dim=-1)
        ids = scores.argsort(descending=True, stable=True)[:3].tolist()
        return [(self.labels[index], scores[index].item()) for index in ids]

    @torch.inference_mode()
    def catalog_ids(self, titles):
        print(f"Classifying {len(titles):,} Milvus catalog titles with mmBERT", flush=True)
        ids = []
        for start in range(0, len(titles), 64):
            ids.extend(self.logits(titles[start:start + 64]).argmax(dim=-1).tolist())
        return ids


def progress_panel(completed=0, running=False, *, skip_category=False):
    steps = []
    for index, label in enumerate(STAGES):
        state, status = ("", "等待") if running else ("", "待开始")
        if index == 0 and skip_category:
            state, status = "is-done", "全库模式 · 跳过"
        elif index < completed:
            state, status = "is-done", "已完成"
        elif running and index == completed:
            state, status = "is-active", "进行中"
        steps.append(f'<div class="match-stage {state}"><strong>{label}</strong><small>{status}</small></div>')
    return '<div class="match-stages" aria-live="polite">' + "".join(steps) + '</div>'


def recall_panel(batches, *, category_note, overlap=None):
    routes = []
    for key, batch in batches.items():
        label = FULL if key is None else CATEGORY
        routes.append(
            f'<article class="match-recall-route"><h3>{label}</h3><dl class="match-metrics">'
            f'<div><dt>候选池</dt><dd>{batch.pool_size:,}</dd></div>'
            f'<div><dt>召回条数</dt><dd>{len(batch.indices)}</dd></div>'
            f'<div><dt>检索耗时</dt><dd>{batch.recall_ms:.1f} ms</dd></div></dl></article>'
        )
    shared = f"<small>两路共有 {overlap} 条候选</small>" if overlap is not None else ""
    return ('<section aria-label="召回概览"><div class="match-section-header">'
            f'<h2>召回概览</h2>{shared}</div><p class="match-recall-meta">{escape(category_note)}</p>'
            '<div class="match-recall-routes">' + "".join(routes) + '</div></section>')


def result_panel(results, image_path):
    cards = []
    for key, result in results.items():
        scope = FULL if key is None else CATEGORY
        matches = result["matches"]
        if matches:
            best = matches[0]
            heading = "找到疑似同款"
            detail = f"{len(matches)} 条候选通过 · 最高分 {best['score']:.4f}"
            image = quote(str(image_path(best["posting_id"]).resolve()))
            candidate = (f'<div class="match-candidate"><img src="gradio_api/file={image}" '
                         f'alt="" width="64" height="64"><p>{escape(best["title"])}</p></div>')
            style = ""
        else:
            heading = "暂无候选通过阈值"
            detail = "同类范围内暂无通过候选，可尝试全库召回。" if key is not None else "可更换标题或主图后再试。"
            candidate = ""
            style = " is-empty"
        cards.append(f'<article class="match-verdict{style}"><small>{scope}</small>'
                     f'<strong>{heading}</strong><p>{detail}</p>{candidate}</article>')
    return ('<section aria-label="识别结果" aria-live="polite"><div class="match-verdicts">'
            + "".join(cards) + '</div><p class="match-verdict-note">'
            '通过阈值的候选可进一步核对型号、规格和包装数量。</p></section>')


def build_demo(service, classifier):
    presets = {name: posting for name, posting in EXAMPLES.items() if posting in service.by_id}

    gallery_ids = tuple(service.by_id)

    def load_posting(posting):
        if posting is None:
            return "", None, None
        title = service.rows[service.by_id[posting]]["title"]
        with Image.open(service.image_path(posting)) as image:
            return title, image.convert("RGB"), posting

    def load_example(name):
        return load_posting(presets.get(name))

    def draw_samples():
        ids = random.sample(gallery_ids, min(RANDOM_SAMPLE_SIZE, len(gallery_ids)))
        cards = [(str(service.image_path(posting)), service.rows[service.by_id[posting]]["title"])
                 for posting in ids]
        return cards, ids

    def select_sample(ids, event: gr.SelectData):
        if not event.selected or not isinstance(event.index, int) or not 0 <= event.index < len(ids):
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return (*load_posting(ids[event.index]), None)

    def clear():
        hidden = gr.update(visible=False)
        return (progress_panel(), "", "", "", hidden, [], hidden, [],
                hidden, [], [], hidden, [], [])

    def present_recall(batch):
        cards = []
        for rank, (index, score) in enumerate(zip(batch.indices[:8], batch.similarities[:8]), 1):
            row = service.rows[index]
            cards.append((str(service.image_path(row["posting_id"])),
                          f"#{rank} · 召回 {score:.4f} · {row['title']}"))
        return gr.update(visible=True), cards

    def present(result):
        cards, table = [], []
        for rank, item in enumerate(result["candidates"], 1):
            status = "通过" if item["is_match"] else "未通过"
            table.append([rank, item["title"], item["posting_id"], item["recall_rank"],
                          round(item["recall_score"], 6), round(item["score"], 6), status])
            if rank <= 8:
                cards.append((str(service.image_path(item["posting_id"])),
                              f"#{rank} · {item['score']:.4f} · {status} · {item['title']}"))
        return gr.update(visible=True), cards, table

    def search(title, image, scope, sample_posting):
        title = (title or "").strip()
        if not title or len(title) > MAX_TITLE or image is None:
            raise gr.Error(f"请输入 1–{MAX_TITLE} 字符的商品标题，并上传一张主图。")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise gr.Error("请上传不超过 2500 万像素的图片。")
        if scope not in (FULL, CATEGORY, COMPARE):
            raise gr.Error("请选择召回范围。")

        full_only = scope == FULL
        stage = 1 if full_only else 0
        yield (progress_panel(stage, running=True, skip_category=full_only), *clear()[1:])
        category = None
        category_note = "全库模式跳过类目预测"
        if not full_only:
            predictions = classifier.predict(title)
            category = classifier.ids_by_label[predictions[0][0]]
            scores = " · ".join(f"{label} {score:.1%}" for label, score in predictions)
            category_note = f"预测类目　{scores}（用于同类路线）"
        selected = {FULL: (None,), CATEGORY: (category,), COMPARE: (None, category)}[scope]
        excluded = ()
        if sample_posting in service.by_id:
            index = service.by_id[sample_posting]
            if title == service.rows[index]["title"].strip():
                with Image.open(service.image_path(sample_posting)) as source:
                    if source.size == image.size and not ImageChops.difference(
                        source.convert("RGB"), image.convert("RGB")
                    ).getbbox():
                        excluded = (index,)
        unchanged = tuple(gr.skip() for _ in outputs[1:])
        if not full_only:
            yield (progress_panel(1, running=True), *unchanged)
        batches = service.retrieve_many(title, image, top_k=50, categories=selected, excluded=excluded)
        overlap = len(set(batches[None].indices) & set(batches[category].indices)) if scope == COMPARE else None
        overview = recall_panel(batches, category_note=category_note, overlap=overlap)
        hidden = gr.update(visible=False)
        full_recall = present_recall(batches[None]) if None in batches else (hidden, [])
        category_recall = present_recall(batches[category]) if not full_only else (hidden, [])
        recall = (*full_recall, *category_recall)
        yield (progress_panel(2, running=True, skip_category=full_only), overview, "", "", *recall,
               hidden, [], [], hidden, [], [])

        results = {key: service.rerank(batch, include_candidates=True) for key, batch in batches.items()}
        yield (progress_panel(3, skip_category=full_only), gr.skip(),
               f'<div class="match-section-header"><h2>同款精判</h2><small>精判阈值 {service.threshold:.6f}</small></div>', result_panel(results, service.image_path),
               *(gr.skip() for _ in recall),
               *(present(results[None]) if None in results else (hidden, [], [])),
               *(present(results[category]) if not full_only and category in results else (hidden, [], [])))

    first = next(iter(presets), None)
    title, image, posting = load_example(first)
    hero_data = b64encode(HERO_IMAGE.read_bytes()).decode("ascii")
    css = CSS + f'.match-cover {{ --hero-art: url("data:image/webp;base64,{hero_data}"); }}'
    with gr.Blocks(title="电商商品同款识别", theme=gr.themes.Soft(primary_hue="violet"), css=css) as app:
        gr.HTML('<header class="match-cover">'
                '<h1>电商商品同款识别</h1><p>提交标题和主图，查找图库里的疑似同款。</p></header>')
        sample_posting = gr.State(posting)
        with gr.Row(elem_id="matching-workbench"):
            with gr.Column(scale=4, elem_id="matching-input"):
                example = gr.Dropdown(list(presets), label="商品样例", value=first)
                query_title = gr.Textbox(label="商品标题", value=title, lines=2)
                query_image = gr.Image(label="商品主图", value=image, type="pil", format="png", sources=["upload", "clipboard"],
                                       height=240, elem_id="query-photo")
                scope = gr.Radio([FULL, CATEGORY, COMPARE], value=FULL, label="召回范围")
                run = gr.Button("查找同款", variant="primary", elem_id="match-run")
            with gr.Column(scale=6, elem_id="matching-results"):
                steps = gr.HTML(value=progress_panel(), show_label=False)
                recall_summary = gr.HTML(elem_classes=["match-inline"])
                verdict_summary = gr.HTML(elem_classes=["match-inline"])
                verdict = gr.HTML(elem_classes=["match-inline"])
        with gr.Accordion("随机样例", open=False, elem_classes=["match-route"]):
            redraw = gr.Button("换一批随机样例", size="sm")
            random_gallery = gr.Gallery(label="点击图片载入查询", columns=4, object_fit="contain",
                                        height=310, elem_classes=["match-cards"])
            random_ids = gr.State([])
        app.load(draw_samples, outputs=[random_gallery, random_ids], api_name=False)
        redraw.click(draw_samples, outputs=[random_gallery, random_ids], api_name="random_samples")

        recall_outputs = []
        for label in (FULL, CATEGORY):
            with gr.Accordion(f"{label} · 召回结果", visible=False, elem_classes=["match-route"]) as panel:
                cards = gr.Gallery(label="按召回分数展示前 8 条", columns=4, object_fit="contain",
                                   height=300, elem_classes=["match-cards"])
            recall_outputs.extend((panel, cards))
        outputs = [steps, recall_summary, verdict_summary, verdict, *recall_outputs]
        for label in (FULL, CATEGORY):
            with gr.Accordion(f"{label} · 精判结果", visible=False, elem_classes=["match-route"]) as panel:
                cards = gr.Gallery(label="前 8 条候选图片", columns=4, object_fit="contain", height=330, elem_classes=["match-cards"])
                table = gr.Dataframe(headers=CANDIDATE_HEADERS, interactive=False, label="全部精判候选", elem_classes=["match-table"],
                                     wrap=True, max_height=535,
                                     column_widths=["8%", "33%", "18%", "9%", "11%", "11%", "10%"],
                                     datatype=["number", "str", "str", "number", "number", "number", "str"])
            outputs.extend((panel, cards, table))

        example.input(load_example, example, [query_title, query_image, sample_posting],
                      api_name="load_example").then(clear, outputs=outputs, api_name=False)

        random_gallery.select(select_sample, inputs=random_ids,
                              outputs=[query_title, query_image, sample_posting, example],
                              api_name=False).then(clear, outputs=outputs, api_name=False)

        def clear_edit():
            return None, None, *clear()

        for component in (query_title, query_image):
            component.input(clear_edit, outputs=[sample_posting, example, *outputs], api_name=False)
        # Search clears its own outputs before streaming results for the submitted scope.
        run.click(search, [query_title, query_image, scope, sample_posting], outputs,
                  api_name="find_matches", show_progress="hidden", trigger_mode="always_last")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--milvus-uri", default="runs/listing-check/catalog.db")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    classifier = TitleClassifier(args.device, dtype)

    def catalog_index(dimension, identity, posting_ids, build_vectors, titles):
        return MilvusGallery(args.milvus_uri, dimension, identity, posting_ids, build_vectors,
                             classifier_identity=classifier.identity,
                             classify_gallery=lambda: classifier.catalog_ids(titles))

    service = ListingCheck(args.device, index_factory=catalog_index)
    build_demo(service, classifier).queue().launch(
        server_name="127.0.0.1", server_port=args.port, share=False,
        allowed_paths=[str(IMAGE_ROOT.resolve())],
    )


if __name__ == "__main__":
    main()
