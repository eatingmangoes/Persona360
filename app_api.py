from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Depends
from typing import Annotated
import os, tempfile, zipfile, secrets, asyncio, shutil, traceback
import core_logic as core

app = FastAPI(title="Personality AI API")

@app.on_event("startup")
async def startup():
    core.load_models()

# --- API KEY AUTHENTICATION ---
async def verify_api_key(x_api_key: Annotated[str, Header()]):
    """
    Checks the 'x-api-key' header against the database.
    Returns the Owner Name if valid, else raises 403.
    """
    owner = core.validate_api_key(x_api_key)
    if not owner:
        raise HTTPException(status_code=403, detail="Invalid or inactive API Key")
    return owner

# --- PREDICTION ENDPOINT ---
@app.post("/predict")
async def api_predict(
    file: UploadFile = File(...),
    mode: str = Form("audio"),  # Options: 'audio', 'video', 'multimodal'
    age: int = Form(30),
    gender: str = Form("unknown"),
    owner: str = Depends(verify_api_key)
):
    # 1. Validate Mode
    valid_modes = [core.MODE_AUDIO, core.MODE_VIDEO, core.MODE_MULTIMODAL]
    if mode.lower() not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'. Options: {valid_modes}")

    # 2. Map Mode to Boolean (for legacy core function compatibility)
    # True if video/multimodal, False if audio
    use_video_bool = (mode.lower() != core.MODE_AUDIO)

    # 3. Create Temp Directory
    rid = secrets.token_hex(4)
    tmp_dir = os.path.join(tempfile.gettempdir(), f"api_{rid}")
    os.makedirs(tmp_dir, exist_ok=True)
    fpath = os.path.join(tmp_dir, file.filename)
    
    try:
        # 4. Save Uploaded File
        with open(fpath, "wb") as f:
            f.write(await file.read())
        
        target = fpath

        # 5. Automatic Unzip Logic
        if file.filename.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(fpath, 'r') as z: 
                    z.extractall(tmp_dir)
                
                # Find first valid media file in the zip
                valid_exts = ('.mp4', '.wav', '.mp3', '.mov', '.m4a', '.avi', '.mkv')
                found = False
                for root, _, files in os.walk(tmp_dir):
                    for n in files:
                        if n.lower().endswith(valid_exts):
                            if not n.startswith("._"): # Ignore macOS metadata
                                target = os.path.join(root, n)
                                found = True
                                break
                    if found: break
                
                if not found:
                    raise HTTPException(400, "No valid media files found inside ZIP")
                    
            except zipfile.BadZipFile:
                raise HTTPException(400, "Invalid ZIP file format")

        # 6. Run Analysis (Non-blocking Thread)
        loop = asyncio.get_event_loop()
        rns, scores, details, feats = await loop.run_in_executor(
            core.executor, 
            core.analyze_file, 
            target, age, gender, use_video_bool
        )
        
        # 7. Log Transaction to Database
        # We record the API Owner Name as the username
        rid_db = core.create_record(f"API:{owner}", os.path.basename(target), mode, "API", age, gender)
        core.update_success(rid_db, rns, scores, details, feats)

        # 8. Return JSON Response
        return {
            "status": "success",
            "request_id": rid_db,
            "file": os.path.basename(target),
            "mode_used": mode,
            "rns_prob": round(rns, 4),
            "predictions": scores,
            "details": details
        }

    except Exception as e:
        # Log stack trace to console for debugging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
        
    finally:
        # 9. Cleanup Temp Files
        if os.path.exists(tmp_dir): 
            try:
                shutil.rmtree(tmp_dir)
            except:
                pass # Ignore cleanup errors

if __name__ == "__main__":
    import uvicorn
    # Runs on Port 2284 to avoid conflict with Dashboard (2283)
    uvicorn.run(app, host="0.0.0.0", port=8290)