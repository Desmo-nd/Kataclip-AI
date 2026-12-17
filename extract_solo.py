"""Director CLI - Extract clean, solo, in-focus clips of your target person for Filmora."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from director.config import ExtractionConfig, ensure_project_folders
from director.extractor import ProgressEvent, SoloExtractor

console = Console()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="extract_solo.py",
        description="Director: Extract solo, in-focus clips of a target subject from raw footage.",
    )
    p.add_argument(
        "--project",
        dest="project_folder",
        help="Per-person folder holding raw videos (saves into reference_faces/, solo_clips/, broll_clips/ inside it)",
    )
    p.add_argument("--input", dest="input_folder", help="Folder with raw videos (default: raw_videos)")
    p.add_argument("--refs", dest="reference_folder", help="Folder with reference photos (default: reference_faces)")
    p.add_argument("--output", dest="output_folder", help="Folder for solo clips (default: solo_clips)")
    p.add_argument("--similarity", type=float, help="Face similarity threshold 0.30-0.65 (default: 0.42)")
    p.add_argument("--min-face", type=float, help="Min face area %% of frame, e.g. 2.5 for 2.5%%")
    p.add_argument("--min-duration", type=float, help="Minimum clip length in seconds (default: 2.0)")
    p.add_argument("--max-duration", type=float, help="Maximum clip length in seconds (default: 10.0)")
    p.add_argument("--scene-threshold", type=float, help="Scene cut sensitivity (default: 27.0)")
    p.add_argument(
        "--long-shot-mode",
        choices=["chunks", "best_single"],
        help="How to handle long solo shots: 'chunks' or 'best_single'",
    )
    p.add_argument("--max-chunks", type=int, help="Max chunks per unbroken solo scene (default: 3)")
    p.add_argument("--keep-audio", action="store_true", help="Keep original video audio instead of muting")
    p.add_argument("--copy", action="store_true", help="Use instant stream-copy instead of frame-accurate H.264")
    p.add_argument("--no-sharpness", action="store_true", help="Disable face focus/blur filtering")
    p.add_argument("--allow-multi-face", action="store_true", help="Allow other faces in frame (disables strict solo)")
    p.add_argument("--no-broll", action="store_true", help="Skip lifestyle B-roll extraction (solo person only)")
    p.add_argument("--broll-only", action="store_true", help="Only extract lifestyle B-roll (skip solo person)")
    p.add_argument(
        "--broll-topics",
        nargs="*",
        help="B-roll preset keys (cars_and_jets, concerts, mansions, bedrooms, yachts, watches)",
    )
    p.add_argument("--custom-topics", nargs="*", help="Custom B-roll keywords (e.g. 'helicopter' 'penthouse')")
    p.add_argument("--broll-threshold", type=float, help="CLIP similarity threshold 0.18-0.36 (default: 0.25)")
    p.add_argument(
        "--blur-captions",
        choices=["auto", "off"],
        help="Dynamic AI OCR subtitle blur: 'auto' (tracks exact words on subtitled clips, skips clean clips) or 'off'",
    )
    p.add_argument("--max-per-setup", type=int, help="Max best clips per repeated visual setup (default: 3)")
    p.add_argument("--max-per-source", type=int, help="Max best diverse clips per source video per category (default: 3; 0=unlimited)")
    p.add_argument("--no-curate", action="store_true", help="Disable post-extraction quality & repeat curation")
    p.add_argument("--videos", nargs="*", help="Optional specific filenames inside raw_videos/ to process")
    p.add_argument("--save-config", action="store_true", help="Save these overrides to config.json")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cfg = ExtractionConfig.load()
    if args.project_folder:
        cfg.set_project_folder(args.project_folder)
    if args.input_folder:
        cfg.input_folder = args.input_folder
    if args.reference_folder:
        cfg.reference_folder = args.reference_folder
    if args.output_folder:
        cfg.output_folder = args.output_folder
    if args.similarity is not None:
        cfg.similarity_threshold = args.similarity
    if args.min_face is not None:
        cfg.min_face_area_ratio = args.min_face / 100.0
    if args.min_duration is not None:
        cfg.min_clip_duration = args.min_duration
    if args.max_duration is not None:
        cfg.max_clip_duration = args.max_duration
    if args.scene_threshold is not None:
        cfg.scene_threshold = args.scene_threshold
    if args.long_shot_mode:
        cfg.long_shot_mode = args.long_shot_mode
    if args.max_chunks is not None:
        cfg.max_chunks_per_scene = args.max_chunks
    if args.keep_audio:
        cfg.strip_audio = False
    if args.copy:
        cfg.export_mode = "copy"
    if args.no_sharpness:
        cfg.enable_sharpness_filter = False
    if args.allow_multi_face:
        cfg.strict_solo = False
    if args.no_broll:
        cfg.extract_broll = False
    if args.broll_only:
        cfg.extract_solo = False
        cfg.extract_broll = True
    if args.broll_topics is not None:
        cfg.broll_topics = args.broll_topics
    if args.custom_topics is not None:
        cfg.custom_broll_topics = args.custom_topics
    if args.broll_threshold is not None:
        cfg.broll_similarity_threshold = args.broll_threshold
    if args.blur_captions:
        cfg.caption_blur_mode = args.blur_captions
    if args.max_per_setup is not None:
        cfg.max_clips_per_setup = args.max_per_setup
    if args.max_per_source is not None:
        cfg.max_clips_per_source = args.max_per_source
    if args.no_curate:
        cfg.enable_smart_curation = False
    if args.videos:
        cfg.selected_videos = args.videos

    ensure_project_folders(cfg)
    if args.save_config:
        cfg.save()

    broll_summary = (
        ", ".join(cfg.broll_topics + cfg.custom_broll_topics) if cfg.extract_broll else "disabled"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]Director — Solo Subject & Lifestyle B-Roll Auto-Cutter[/bold cyan]\n"
            f"Raw videos: [white]{cfg.input_path}[/white]\n"
            f"References: [white]{cfg.reference_path}[/white]\n"
            f"Solo out:   [white]{cfg.output_path}[/white] (enabled={cfg.extract_solo})\n"
            f"B-Roll out: [white]{cfg.broll_output_path}[/white] ({broll_summary})\n"
            f"Solo rules: similarity >= [yellow]{cfg.similarity_threshold:.2f}[/yellow], "
            f"face >= [yellow]{cfg.min_face_area_ratio * 100:.1f}%[/yellow], "
            f"strict_solo=[yellow]{cfg.strict_solo}[/yellow]",
            border_style="cyan",
        )
    )

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.percentage:>5.1f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Starting...", total=100.0)

            def on_progress(ev: ProgressEvent) -> None:
                progress.update(task_id, completed=ev.percent, description=ev.message[:90])
                if ev.stage == "cutting":
                    console.print(f"  [green][SAVED][/green] {ev.message}")
                elif ev.stage == "loading_references" and "Learned" in ev.message:
                    console.print(f"  [cyan][INFO][/cyan] {ev.message}")

            extractor = SoloExtractor(cfg, progress_cb=on_progress)
            records = extractor.run()

        solo_n = sum(1 for r in records if r.output_root == "solo")
        broll_n = sum(1 for r in records if r.output_root == "broll")
        console.print(
            f"\n[bold green]Finished![/bold green] Extracted [bold]{solo_n}[/bold] solo clip(s) into "
            f"[underline]{cfg.output_path}[/underline] and [bold]{broll_n}[/bold] B-roll clip(s) into "
            f"[underline]{cfg.broll_output_path}[/underline]."
        )
        console.print("Tip: Drop solo_clips on Track 1 and broll_clips subfolders on Track 2 in Filmora.")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(f"\n[bold red]Setup needed:[/bold red] {exc}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled by user.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
