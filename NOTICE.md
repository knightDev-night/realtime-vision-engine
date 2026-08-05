# Third-party licences

The code in this repository is released under the [MIT License](LICENSE).
Its dependencies are not, and one of them carries obligations worth
understanding before you deploy or reuse this project.

## Ultralytics YOLO — AGPL-3.0

This project uses [Ultralytics](https://github.com/ultralytics/ultralytics) for
model loading and inference. Ultralytics is licensed under **AGPL-3.0**, a
copyleft licence.

The practical consequence: AGPL-3.0 extends copyleft to *network* use. Running
AGPL software as a service that users interact with over a network — which is
exactly what this project does — is treated like distributing it. If you deploy
a derivative of this project publicly, the AGPL asks that the corresponding
source be made available to its users.

Ultralytics offers a commercial licence for cases where AGPL obligations are not
workable: <https://www.ultralytics.com/license>

This note is a pointer, not legal advice. If you intend to use this in a
commercial or closed-source product, read the licence yourself or ask someone
qualified.

## Everything else

| Dependency | Licence |
|---|---|
| FastAPI, Starlette, Pydantic | MIT |
| Uvicorn | BSD-3-Clause |
| SQLAlchemy, aiosqlite | MIT |
| OpenCV (`opencv-python-headless`) | Apache-2.0 |
| NumPy | BSD-3-Clause |
| PyTorch, TorchVision | BSD-3-Clause |
| Pillow | MIT-CMU |
| React, React DOM | MIT |
| Vite, TailwindCSS, TypeScript | MIT / Apache-2.0 |

## Model weights

`yolov8n.pt` is downloaded at runtime from the Ultralytics releases and is
covered by the Ultralytics licence above. It is trained on the
[COCO dataset](https://cocodataset.org/), whose annotations are released under
CC BY 4.0.

No weights are committed to this repository.
