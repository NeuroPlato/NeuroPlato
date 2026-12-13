"""Interactive demo. Run from the repository:  python demo/app.py   (same as `neuroplato demo`)."""
import argparse

from neuroplato.demo import launch

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=None, help="Hugging Face repository or local folder with the weights")
    p.add_argument("--device", default="cpu")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    launch(a.repo, a.device, port=a.port, browser=not a.no_browser)
