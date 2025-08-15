# Visual Search API

A FastAPI-based service for visual search in PDF documents using ColPali and ColQwen models. This API allows you to upload PDF files, index their pages as images, and perform visual similarity search queries.

## Features

- Upload and index PDF files for visual search
- Search for visually similar pages using text queries
- Supports ColPali and ColQwen2.5 models
- RESTful API endpoints for indexing, searching, collection management, and health checks
- Efficient memory and resource management

## Requirements

See [requirements.txt](requirements.txt) for all dependencies.

Install with:

```sh
pip install -r requirements.txt
```

## Usage

### Start the API server

```sh
uvicorn main:app --host 0.0.0.0 --port 8000
```

### API Endpoints

- `GET /` — Health and status check
- `GET /health` — Detailed health info
- `GET /models` — List supported models
- `POST /index` — Upload and index PDF files
- `POST /search` — Search indexed PDFs by query
- `GET /collections` — List active collections
- `DELETE /collection/{collection_name}` — Delete a collection
- `POST /cleanup` — Manual cleanup of temp files and memory
- `GET /stats` — Application statistics

See [main.py](main.py) for full endpoint details.

## Configuration

Edit [config.py](config.py) or use environment variables to customize settings such as supported models, device, storage paths, and server options.
