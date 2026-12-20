# Space Sync

AI-assisted 3D room reconstruction and interactive interior design.

## Architecture
- `apps/web`: Next.js / React Three Fiber room editor (planned)
- `apps/api`: FastAPI room and project service
- `packages/reconstruction`: OpenCV, COLMAP and Open3D processing (planned)

## Getting started

### API
```bash
cd apps/api
python -m venv .venv
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest
```

API: http://127.0.0.1:8000/docs

### Web
```bash
cd apps/web
npm install
npm run dev
```

Web: http://localhost:3000

## Development milestones
- [x] Repository foundation and API starter
- [ ] Interactive room editor
- [ ] Upload and frame extraction
- [ ] Camera pose estimation
- [ ] Dense reconstruction and editable geometry
- [ ] Furniture optimization and deployment

No reconstruction or accuracy claims are made until evaluated on real images.
