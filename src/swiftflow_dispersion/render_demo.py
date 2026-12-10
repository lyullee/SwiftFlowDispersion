"""Render synthetic LH2 simulations with 3D concentration isosurfaces."""
from contextlib import ExitStack
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

W, H, SCENE_H = 1200, 768, 572
FPS = 6
LEVELS = ((.10, "#2468E9", .19), (.50, "#04B6DF", .30), (1., "#39B36E", .37),
          (2., "#F7BA27", .61), (4., "#E64224", .93))
BG, INK, MUTED = "#F0F4F7", "#142C40", "#49637A"
CAMERA = ((7, -91, 53), (32, 24, 1.5), (0, 0, 1))
SIDE = ((24, -112, 24), (33, 24, 0), (0, 0, 1))
FONT_DIR = Path("C:/Windows/Fonts")
FONT_NAMES = {False: "segoeui.ttf", True: "segoeuib.ttf"}


def font(size, bold=False):
    path = FONT_DIR / FONT_NAMES[bold]
    return ImageFont.truetype(str(path if path.exists() else "DejaVuSans.ttf"), size)


def tag(draw, x, y, text, size=17):
    draw.text((x, y), text, fill=MUTED, font=font(size))


def canvas(scene, title, time_s, volume, side=False):
    img = Image.new("RGB", (W, H), BG)
    img.paste(Image.fromarray(scene), (0, 106))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 104), fill=INK)
    d.rectangle((0, 0, 8, 104), fill="#06B6D4")
    d.text((33, 13), "LIQUID HYDROGEN DISPERSION", fill="#96DEEF", font=font(15, True))
    d.text((33, 35), title, fill="white", font=font(37, True))
    d.text((1168, 20), f"{time_s:04.1f} s", fill="white", font=font(31, True), anchor="ra")
    d.text((1168, 59), "RELEASE ON" if time_s <= 16 else "RELEASE ENDED",
           fill="#96DEEF", font=font(15, True), anchor="ra")
    d.rounded_rectangle((27, 114, 438, 146), radius=7, fill="#E3EAF1")
    tag(d, 37, 119, ("LOW SIDE VIEW" if side else "3D SIDE PERSPECTIVE") + "   /   4 m/s WEST WIND", 15)
    d.rounded_rectangle((838, 117, 1173, 184), radius=10, fill="#E3EAF1")
    tag(d, 852, 124, "COMPUTED VOLUME AT OR ABOVE 4 vol%", 14)
    d.text((852, 141), f"{volume:,.1f} m³", fill=INK, font=font(25, True))
    d.line((30, 667, W - 30, 667), fill="#B2C2CF", width=1)
    d.text((32, 687), "H₂ iso-surfaces (vol%)", fill=INK, font=font(18, True))
    for i, (iso, color, _) in enumerate(LEVELS):
        x = 252 + i * 114
        d.rounded_rectangle((x, 689, x + 22, 708), radius=4, fill=color)
        tag(d, x + 31, 687, f"{iso:.2f}".rstrip("0").rstrip("."), 18)
    d.ellipse((866, 692, 881, 707), fill="#A847D0")
    tag(d, 888, 687, "Release point", 18)
    tag(d, 32, 730, "Synthetic example  •  1 s cell averages  •  Volume based on grid cells  •  Display frames interpolated", 16)
    return np.asarray(img)


class Scene:
    def __init__(self, config, axes):
        self.plotter = pv.Plotter(off_screen=True, window_size=(W, SCENE_H))
        self.plotter.set_background(BG)
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.enable_depth_peeling(number_of_peels=10, occlusion_ratio=.01)
        self.plotter.add_mesh(pv.Box(bounds=(0, 64, 0, 48, -.38, -.08)), color="#C7D4DF",
                              show_edges=True, edge_color="#A9BBCD")
        lines = pv.merge([pv.Line((x, 0, -.067), (x, 48, -.067)) for x in range(0, 65, 8)] +
                         [pv.Line((0, y, -.067), (64, y, -.067)) for y in range(0, 49, 8)])
        self.plotter.add_mesh(lines, color="#ADC0CD", line_width=1)
        for x, y, dx, dy, height in config["boxes"]:
            box = pv.Box(bounds=(x, x + dx, y, y + dy, 0, height))
            self.plotter.add_mesh(box, color="#758B9C", show_edges=True, edge_color="#3C586E",
                                  line_width=1.3, ambient=.48)
        nozzle = config["source"]["vapor_xyz_m"]
        self.plotter.add_mesh(pv.Sphere(radius=.52, center=nozzle), color="#A847D0", smooth_shading=True)
        self.plotter.add_mesh(pv.Arrow(start=(5, 5, .06), direction=(1, 0, 0), scale=9,
                                      shaft_radius=.05, tip_radius=.11),
                              color="#146387", lighting=False)
        self.plotter.add_mesh(pv.Line((43, 4, .06), (53, 4, .06)), color=INK, line_width=4)
        for x in (43, 53):
            self.plotter.add_mesh(pv.Line((x, 3.55, .06), (x, 4.45, .06)), color=INK, line_width=3)
        self.plotter.add_point_labels([(48, 2, .06)], ["10 m"], font_size=16, text_color=INK,
                                     show_points=False, always_visible=True, shape_opacity=0)
        self.grid = pv.ImageData(dimensions=tuple(map(len, axes)),
                                 origin=tuple(float(axis[0]) for axis in axes),
                                 spacing=tuple(float(axis[1] - axis[0]) for axis in axes))
        self.contours = []
        self.set_camera()

    def set_camera(self, side=False):
        self.plotter.camera_position = SIDE if side else CAMERA
        self.plotter.enable_parallel_projection()
        self.plotter.camera.parallel_scale = 25.5 if side else 28.5

    def draw(self, frame):
        for actor in self.contours:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.contours = []
        self.grid.point_data["hydrogen"] = frame.ravel(order="C")
        peak = frame.max()
        for value, color, opacity in LEVELS:
            if peak <= value:
                continue
            mesh = self.grid.contour([value], scalars="hydrogen", method="flying_edges")
            if mesh.n_points:
                actor = self.plotter.add_mesh(mesh, color=color, opacity=opacity, smooth_shading=True,
                                              ambient=.41, diffuse=.60, specular=.13, reset_camera=False,
                                              render=False)
                self.contours.append(actor)
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)

    def close(self):
        self.plotter.close()


def video(path):
    return imageio.get_writer(path, fps=FPS, codec="libx264", quality=8,
                              macro_block_size=8, pixelformat="yuv420p",
                              ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])


def render_case(root, fields, output, name, title, side_video):
    field = fields / f"case-{name}"
    config = json.loads((root / "inputs" / f"{name}.json").read_text())
    summary = json.loads((field / "summary.json").read_text())
    dest = output / name
    dest.mkdir(exist_ok=side_video)
    if not side_video:
        (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with np.load(field / "field.npz", allow_pickle=False) as data:
        clean = np.nan_to_num(data["h2_volpct_from_mean"], nan=0.)
        volumes = data["volume_above_4volpct_m3"]
        times = data["time_bounds_s"][:, 1]
        scene = Scene(config, [data[k] for k in ("x", "y", "z")])
    assert clean.shape[0] == 30 and np.any(clean >= 4.) and np.isfinite(clean).all()
    chosen = 13
    try:
        if not side_video:
            show = canvas(scene.draw(clean[chosen]), title, times[chosen], volumes[chosen])
            Image.fromarray(show).save(dest / "preview.png")
            scene.set_camera(side=True)
            side = canvas(scene.draw(clean[chosen]), title, times[chosen], volumes[chosen], side=True)
            Image.fromarray(side).save(dest / "side-view.png")
        scene.set_camera(side=side_video)
        filename = "dispersion-side.mp4" if side_video else "dispersion.mp4"
        with video(dest / filename) as writer:
            old = np.zeros_like(clean[0])
            writer.append_data(canvas(scene.draw(old), title, 0., 0., side=side_video))
            for new_idx, frame in enumerate(clean):
                writer.append_data(canvas(scene.draw((old + frame) * .5), title, times[new_idx] - .5,
                                          volumes[new_idx - 1] if new_idx else 0., side=side_video))
                writer.append_data(canvas(scene.draw(frame), title, times[new_idx], volumes[new_idx], side=side_video))
                old = frame
        return dict(case=name, title=title, peak_volume_m3=float(volumes.max()),
                    peak_time_s=float(times[volumes.argmax()]), time_30s_volume_m3=float(volumes[-1]),
                    release_kg=summary["release_supplied_kg"], balance_error_kg=summary["balance_error_kg"],
                    transport_s=summary["timings_s"]["transport"])
    finally:
        scene.close()


def tapestry(images):
    panel_w, panel_h, gap, top = 576, 368, 14, 112
    result = Image.new("RGB", (1784, 896), "#DAE5ED")
    d = ImageDraw.Draw(result)
    d.rectangle((0, 0, result.width, 98), fill=INK)
    d.rectangle((0, 0, 9, 98), fill="#06B6D4")
    d.text((25, 9), "SYNTHETIC LH₂ RELEASE", fill="#96DEEF", font=font(16, True))
    d.text((25, 29), "Three-dimensional dispersion around obstacles", fill="white", font=font(40, True))
    d.text((result.width - 25, 48), "06 geometries", fill="white",
           font=font(24, True), anchor="ra")
    for i, image in enumerate(images):
        image = image.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        result.paste(image, (gap + (panel_w + gap) * (i % 3), top + (panel_h + gap) * (i // 3)))
    return result


def render_batch(root, fields, output, side_video):
    output.mkdir(exist_ok=side_video)
    pv.OFF_SCREEN = True
    cases = json.loads((root / "case-titles.json").read_text())
    summaries = []
    for name, title in cases.items():
        print(f"Rendering {name} {title}", flush=True)
        summaries.append(render_case(root, fields, output, name, title, side_video))
    if not side_video:
        recap = output / "case-metrics.json"
        recap.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        for suffix, label in (("preview.png", "overview.png"), ("side-view.png", "overview-side.png")):
            with ExitStack() as stack:
                images = [stack.enter_context(Image.open(output / name / suffix)) for name in cases]
                tapestry(images).save(output / label)
    source = "dispersion-side.mp4" if side_video else "dispersion.mp4"
    target = "overview-side.mp4" if side_video else "overview.mp4"
    with ExitStack() as stack:
        readers = [stack.enter_context(imageio.get_reader(output / name / source)) for name in cases]
        writer = stack.enter_context(video(output / target))
        for index in range(61):
            images = [Image.fromarray(reader.get_data(index)) for reader in readers]
            writer.append_data(np.asarray(tapestry(images)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side-video", action="store_true")
    args = parser.parse_args()
    render_batch(args.root, args.fields, args.output, args.side_video)


if __name__ == "__main__":
    main()
