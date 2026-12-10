"""Export and run the bundled synthetic liquid-hydrogen examples."""

import argparse
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from .batch import run_batch


def _copy_resource(resource, destination):
    if resource.is_dir():
        destination.mkdir()
        for child in resource.iterdir():
            _copy_resource(child, destination / child.name)
    else:
        destination.write_bytes(resource.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory under an existing parent")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent simulation processes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true", help="Export editable examples without running")
    mode.add_argument("--side-video", action="store_true", help="Also render the low side view")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    destination = args.output.resolve()
    if args.output.is_symlink() or destination.exists() or not destination.parent.is_dir():
        parser.error("output must be a new directory under an existing parent")
    if not args.inputs_only:
        try:
            from .render_demo import render_batch
        except ImportError as error:
            parser.error(f"Video rendering requires the visual extra ({error})")

    with TemporaryDirectory(prefix=".swiftflow-dispersion-demo-", dir=destination.parent) as stage:
        output = Path(stage) / "example"
        output.mkdir()
        inputs = output / "examples"
        _copy_resource(files("swiftflow_dispersion").joinpath("demo_data"), inputs)
        if not args.inputs_only:
            suite = inputs / "obstacles"
            fields = output / "fields"
            media = output / "media"
            run_batch(suite / "cases.json", fields, workers=args.workers, profile=True)
            render_batch(suite, fields, media, side_video=False)
            if args.side_video:
                render_batch(suite, fields, media, side_video=True)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        output.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
