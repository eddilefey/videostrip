"""VideoStrip Flask web application."""

import os
import threading
import uuid
from datetime import datetime

from flask import Flask, render_template, request, jsonify, send_file, abort

import config
from sd_card import find_mounted_media, find_video_files
from pipeline import create_job, get_job, get_all_jobs, run_pipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB for uploads if needed


@app.route("/")
def index():
    """Main page with file picker and controls."""
    return render_template("index.html")


@app.route("/api/media", methods=["GET"])
def api_media():
    """List detected media devices and video files."""
    media = find_mounted_media()
    result = []
    for m in media:
        videos = find_video_files(m["mount_point"])
        result.append({
            **m,
            "videos": videos[:20],  # Limit to 20 largest files
        })
    return jsonify(result)


@app.route("/api/run", methods=["POST"])
def api_run():
    """Start a processing job."""
    data = request.get_json()
    video_path = data.get("video_path")
    buffer_seconds = data.get("buffer_seconds", config.BUFFER_SECONDS)
    min_confidence = data.get("min_confidence", config.YOLO_CONFIDENCE)
    detection_mode = data.get("detection_mode", "yolo")
    novelty_buffer_seconds = data.get("novelty_buffer_seconds", config.NOVELTY_BUFFER_SECONDS)
    novelty_min_confidence = data.get("novelty_min_confidence", config.NOVELTY_CONFIDENCE)
    
    if not video_path:
        return jsonify({"error": "video_path is required"}), 400
    
    if not os.path.exists(video_path):
        return jsonify({"error": f"File not found: {video_path}"}), 400
    
    # Validate detection mode
    if detection_mode not in ["yolo", "novelty", "both"]:
        return jsonify({"error": "detection_mode must be 'yolo', 'novelty', or 'both'"}), 400
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_id = f"job_{timestamp}_{uuid.uuid4().hex[:8]}"
    output_dir = os.path.join(config.OUTPUT_DIR, job_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # Create job
    status = create_job(job_id)
    
    # Start processing in background thread
    thread = threading.Thread(
        target=run_pipeline,
        args=(job_id, video_path, output_dir, buffer_seconds, min_confidence, detection_mode, novelty_buffer_seconds, novelty_min_confidence),
        daemon=True,
    )
    thread.start()
    
    return jsonify({"job_id": job_id, "output_dir": output_dir})


@app.route("/api/status/<job_id>", methods=["GET"])
def api_status(job_id):
    """Get job status."""
    status = get_job(job_id)
    if not status:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(status.get())


@app.route("/api/cancel/<job_id>", methods=["POST"])
def api_cancel(job_id):
    """Cancel a running job."""
    status = get_job(job_id)
    if not status:
        return jsonify({"error": "Job not found"}), 404
    status.request_cancel()
    return jsonify({"message": "Cancellation requested"})


@app.route("/api/jobs", methods=["GET"])
def api_jobs():
    """List all jobs."""
    return jsonify(get_all_jobs())


@app.route("/api/server/stop", methods=["POST"])
def api_server_stop():
    """Stop the Flask server."""
    import os
    import signal
    import threading
    
    def shutdown_server():
        # Give the response time to be sent
        import time
        time.sleep(0.5)
        # Send SIGTERM to self (graceful shutdown)
        os.kill(os.getpid(), signal.SIGTERM)
    
    # Start shutdown in background thread so we can return the response first
    shutdown_thread = threading.Thread(target=shutdown_server, daemon=True)
    shutdown_thread.start()
    
    return jsonify({"message": "Server stopping...", "status": "stopping"})


@app.route("/api/server/status", methods=["GET"])
def api_server_status():
    """Check if server is running."""
    return jsonify({"status": "running", "pid": os.getpid()})


@app.route("/results/<job_id>")
def results_page(job_id):
    """Results page for a completed job."""
    return render_template("results.html", job_id=job_id)


@app.route("/api/results/<job_id>", methods=["GET"])
def api_results(job_id):
    """Get job results (segments, timecodes)."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        if data["status"] != "complete":
            return jsonify({"error": "Job not complete", "status": data["status"]}), 400
        
        # Read the JSON report
        report_path = data.get("report_path")
        if not report_path or not os.path.exists(report_path):
            return jsonify({"error": "Report not found"}), 404
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
        report_path = os.path.join(output_dir, "timecodes.json")
        
        if not os.path.exists(report_path):
            return jsonify({"error": "Job not found"}), 404
    
    import json
    with open(report_path) as f:
        report = json.load(f)
    
    return jsonify(report)


@app.route("/api/download/<job_id>/video", methods=["GET"])
def download_video(job_id):
    """Download the trimmed video."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        output_path = data.get("output_path")
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
        output_path = os.path.join(output_dir, "video_trimmed.mp4")
    
    if not output_path or not os.path.exists(output_path):
        abort(404)
    
    return send_file(
        output_path,
        as_attachment=True,
        download_name="video_trimmed.mp4",
    )


@app.route("/api/download/<job_id>/timecodes.json", methods=["GET"])
def download_timecodes_json(job_id):
    """Download the timecodes JSON report."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        report_path = data.get("report_path")
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
        report_path = os.path.join(output_dir, "timecodes.json")
    
    if not report_path or not os.path.exists(report_path):
        abort(404)
    
    return send_file(
        report_path,
        as_attachment=True,
        download_name="timecodes.json",
        mimetype="application/json",
    )


@app.route("/api/download/<job_id>/timecodes.txt", methods=["GET"])
def download_timecodes_txt(job_id):
    """Download the timecodes text report."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        output_dir = os.path.dirname(data.get("output_path", ""))
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
    
    txt_path = os.path.join(output_dir, "timecodes.txt")
    if not os.path.exists(txt_path):
        abort(404)
    
    return send_file(
        txt_path,
        as_attachment=True,
        download_name="timecodes.txt",
        mimetype="text/plain",
    )


@app.route("/api/download/<job_id>/annotated", methods=["GET"])
def download_annotated_video(job_id):
    """Download the annotated video with detection boxes."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        annotated_path = data.get("annotated_path")
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
        annotated_path = os.path.join(output_dir, "video_annotated.mp4")
    
    if not annotated_path or not os.path.exists(annotated_path):
        abort(404)
    
    return send_file(
        annotated_path,
        as_attachment=True,
        download_name="video_annotated.mp4",
    )


@app.route("/api/download/<job_id>/edge_annotated", methods=["GET"])
def download_edge_annotated_video(job_id):
    """Download the edge detector annotated video."""
    # Try to get from memory first
    status = get_job(job_id)
    
    if status:
        data = status.get()
        edge_annotated_path = data.get("edge_annotated_path")
    else:
        # Job not in memory, try to load from output directory
        output_dir = os.path.join(config.OUTPUT_DIR, job_id)
        edge_annotated_path = os.path.join(output_dir, "video_edge_annotated.mp4")
    
    if not edge_annotated_path or not os.path.exists(edge_annotated_path):
        abort(404)
    
    return send_file(
        edge_annotated_path,
        as_attachment=True,
        download_name="video_edge_annotated.mp4",
    )


if __name__ == "__main__":
    print(f"VideoStrip starting on http://{config.WEB_HOST}:{config.WEB_PORT}")
    print(f"Output directory: {config.OUTPUT_DIR}")
    app.run(host=config.WEB_HOST, port=config.WEB_PORT, debug=config.DEBUG)
