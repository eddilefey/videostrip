// VideoStrip frontend logic

let selectedVideoPath = null;
let currentJobId = null;
let pollInterval = null;

// DOM elements
const mediaList = document.getElementById('media-list');
const videoList = document.getElementById('video-list');
const videoFiles = document.getElementById('video-files');
const manualPath = document.getElementById('manual-path');
const bufferSeconds = document.getElementById('buffer-seconds');
const minConfidence = document.getElementById('min-confidence');
const detectionMode = document.getElementById('detection-mode');
const startBtn = document.getElementById('start-btn');
const cancelBtn = document.getElementById('cancel-btn');
const progressSection = document.getElementById('progress-section');
const progressBar = document.getElementById('progress-bar');
const progressText = document.getElementById('progress-text');
const progressStats = document.getElementById('progress-stats');
const resultsSection = document.getElementById('results-section');
const resultsSummary = document.getElementById('results-summary');
const errorBanner = document.getElementById('error-banner');
const driveFilter = document.getElementById('drive-filter');
const driveCheckboxes = document.getElementById('drive-checkboxes');
const noveltySettings = document.getElementById('novelty-settings');
const noveltyBufferSeconds = document.getElementById('novelty-buffer-seconds');
const noveltyMinConfidence = document.getElementById('novelty-min-confidence');
const yoloSettings = document.getElementById('yolo-settings');

// Store all media data
let allMedia = [];
let selectedDrives = new Set();

// Load media on page load
document.addEventListener('DOMContentLoaded', () => {
    loadMedia();
    checkServerStatus();
});

// Event listeners
manualPath.addEventListener('input', onManualPathChange);
startBtn.addEventListener('click', startProcessing);
cancelBtn.addEventListener('click', cancelProcessing);
document.getElementById('server-stop-btn').addEventListener('click', stopServer);
detectionMode.addEventListener('change', updateNoveltySettingsVisibility);

function showError(message) {
    errorBanner.textContent = message;
    errorBanner.style.display = 'block';
    setTimeout(() => { errorBanner.style.display = 'none'; }, 5000);
}

async function loadMedia() {
    try {
        const response = await fetch('/api/media');
        const media = await response.json();
        
        if (media.length === 0) {
            mediaList.innerHTML = '<p class="loading">No media devices detected. Enter a path manually below.</p>';
            return;
        }
        
        // Store media data
        allMedia = media;
        
        // Initialize selected drives (all checked by default)
        selectedDrives = new Set(media.map(m => m.mount_point));
        
        // Show drive filter if multiple drives
        if (media.length > 1) {
            driveFilter.style.display = 'block';
            renderDriveFilter();
        }
        
        // Render media list and videos
        renderMediaList();
        
    } catch (error) {
        mediaList.innerHTML = '<p class="loading">Error loading media. Enter a path manually below.</p>';
        console.error('Error loading media:', error);
    }
}

function renderDriveFilter() {
    driveCheckboxes.innerHTML = allMedia.map(m => `
        <div class="drive-checkbox">
            <input type="checkbox" id="drive-${m.mount_point.replace(/[^a-zA-Z0-9]/g, '-')}"
                   value="${m.mount_point}"
                   ${selectedDrives.has(m.mount_point) ? 'checked' : ''}>
            <label for="drive-${m.mount_point.replace(/[^a-zA-Z0-9]/g, '-')}">
                ${m.mount_point}
                <span class="drive-info">(${m.size_gb} GB, ${m.filesystem})</span>
            </label>
        </div>
    `).join('');
    
    // Add change handlers
    driveCheckboxes.querySelectorAll('input[type="checkbox"]').forEach(checkbox => {
        checkbox.addEventListener('change', (e) => {
            const mountPoint = e.target.value;
            if (e.target.checked) {
                selectedDrives.add(mountPoint);
            } else {
                selectedDrives.delete(mountPoint);
            }
            renderMediaList();
        });
    });
}

function renderMediaList() {
    // Filter media to only selected drives
    const filteredMedia = allMedia.filter(m => selectedDrives.has(m.mount_point));
    
    if (filteredMedia.length === 0) {
        mediaList.innerHTML = '<p class="loading">No drives selected. Check at least one drive above.</p>';
        videoList.style.display = 'none';
        return;
    }
    
    // Render media list
    mediaList.innerHTML = filteredMedia.map(m => `
        <div class="media-item">
            <div class="media-item-header">
                <span class="media-device">${m.device || 'Unknown'}</span>
                <span>${m.mount_point} (${m.size_gb} GB, ${m.filesystem})</span>
            </div>
        </div>
    `).join('');
    
    // Show videos from the first selected drive with videos
    const mediaWithVideos = filteredMedia.find(m => m.videos && m.videos.length > 0);
    if (mediaWithVideos) {
        showVideos(mediaWithVideos.videos);
    } else {
        videoList.style.display = 'none';
    }
}

function showVideos(videos) {
    videoList.style.display = 'block';
    videoFiles.innerHTML = videos.map(v => `
        <div class="video-item" data-path="${v.path}">
            <div class="video-name">${v.name}</div>
            <div class="video-size">${v.size_gb} GB — ${v.relative_path}</div>
        </div>
    `).join('');
    
    // Add click handlers
    videoFiles.querySelectorAll('.video-item').forEach(item => {
        item.addEventListener('click', () => selectVideo(item));
    });
}

function selectVideo(item) {
    // Remove previous selection
    videoFiles.querySelectorAll('.video-item').forEach(i => i.classList.remove('selected'));
    
    // Select this one
    item.classList.add('selected');
    selectedVideoPath = item.dataset.path;
    manualPath.value = selectedVideoPath;
    startBtn.disabled = false;
}

function onManualPathChange() {
    selectedVideoPath = manualPath.value.trim();
    startBtn.disabled = !selectedVideoPath;
    
    // Deselect any selected video items
    videoFiles.querySelectorAll('.video-item').forEach(i => i.classList.remove('selected'));
}

function updateNoveltySettingsVisibility() {
    const mode = detectionMode.value;
    
    // Show/hide YOLO settings
    if (mode === 'yolo' || mode === 'both') {
        yoloSettings.style.display = 'block';
    } else {
        yoloSettings.style.display = 'none';
    }
    
    // Show/hide novelty settings
    if (mode === 'novelty' || mode === 'both') {
        noveltySettings.style.display = 'block';
    } else {
        noveltySettings.style.display = 'none';
    }
}

async function startProcessing() {
    if (!selectedVideoPath) {
        showError('Please select a video file or enter a path');
        return;
    }
    
    startBtn.style.display = 'none';
    cancelBtn.style.display = 'inline-block';
    progressSection.style.display = 'block';
    resultsSection.style.display = 'none';
    
    try {
        const requestBody = {
            video_path: selectedVideoPath,
            buffer_seconds: parseFloat(bufferSeconds.value) || 5,
            min_confidence: parseFloat(minConfidence.value) || 0.5,
            detection_mode: detectionMode.value,
        };
        
        // Add novelty-specific settings if in novelty or both mode
        if (detectionMode.value === 'novelty' || detectionMode.value === 'both') {
            requestBody.novelty_buffer_seconds = parseFloat(noveltyBufferSeconds.value) || 3;
            requestBody.novelty_min_confidence = parseFloat(noveltyMinConfidence.value) || 0.6;
        }
        
        const response = await fetch('/api/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody),
        });
        
        const data = await response.json();
        
        if (data.error) {
            showError(data.error);
            resetButtons();
            return;
        }
        
        currentJobId = data.job_id;
        startPolling();
    } catch (error) {
        showError('Failed to start processing: ' + error.message);
        resetButtons();
    }
}

function cancelProcessing() {
    if (!currentJobId) return;
    
    fetch(`/api/cancel/${currentJobId}`, { method: 'POST' })
        .then(() => {
            cancelBtn.textContent = 'Cancelling...';
            cancelBtn.disabled = true;
        });
}

function startPolling() {
    pollInterval = setInterval(updateProgress, 500);
}

function stopPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}

async function updateProgress() {
    if (!currentJobId) return;
    
    try {
        const response = await fetch(`/api/status/${currentJobId}`);
        const status = await response.json();
        
        // Update progress bar
        const progress = Math.round(status.progress * 100);
        progressBar.style.width = progress + '%';
        progressText.textContent = status.message;
        
        // Update stats
        const stats = [];
        if (status.frames_processed > 0) {
            stats.push(`${status.frames_processed.toLocaleString()} frames`);
        }
        if (status.fps > 0) {
            stats.push(`${status.fps.toFixed(1)} fps`);
        }
        if (status.eta_seconds !== null && status.eta_seconds > 0) {
            const eta = formatDuration(status.eta_seconds);
            stats.push(`ETA: ${eta}`);
        }
        if (status.detections > 0) {
            stats.push(`${status.detections} person frames`);
        }
        progressStats.textContent = stats.join(' | ');
        
        // Check status
        if (status.status === 'complete') {
            stopPolling();
            showResults(status);
        } else if (status.status === 'failed') {
            stopPolling();
            showError(status.error || 'Processing failed');
            resetButtons();
        } else if (status.status === 'cancelled') {
            stopPolling();
            resetButtons();
        }
    } catch (error) {
        console.error('Error polling status:', error);
    }
}

function showResults(status) {
    // Save jobId before resetButtons clears it
    const completedJobId = currentJobId;
    
    resultsSection.style.display = 'block';
    
    const segments = status.segments || [];
    resultsSummary.innerHTML = `
        <div class="summary-grid">
            <div class="summary-item">
                <div class="summary-label">Segments</div>
                <div class="summary-value">${segments.length}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Status</div>
                <div class="summary-value">Complete</div>
            </div>
        </div>
    `;
    
    // Update download links using the saved jobId
    document.getElementById('view-results-btn').href = `/results/${completedJobId}`;
    document.getElementById('download-video-btn').href = `/api/download/${completedJobId}/video`;
    document.getElementById('download-json-btn').href = `/api/download/${completedJobId}/timecodes.json`;
    document.getElementById('download-txt-btn').href = `/api/download/${completedJobId}/timecodes.txt`;
    
    // NOW reset buttons (clears currentJobId)
    resetButtons();
}

function resetButtons() {
    startBtn.style.display = 'inline-block';
    startBtn.disabled = false;
    cancelBtn.style.display = 'none';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.disabled = false;
    currentJobId = null;
}

function formatDuration(seconds) {
    if (seconds < 60) return Math.round(seconds) + 's';
    if (seconds < 3600) return Math.round(seconds / 60) + 'm';
    const hours = Math.floor(seconds / 3600);
    const mins = Math.round((seconds % 3600) / 60);
    return `${hours}h ${mins}m`;
}

async function checkServerStatus() {
    try {
        const response = await fetch('/api/server/status');
        const data = await response.json();
        
        const indicator = document.querySelector('.status-indicator');
        const text = document.querySelector('.status-text');
        
        if (data.status === 'running') {
            indicator.className = 'status-indicator status-running';
            text.textContent = 'Backend: Running';
        } else {
            indicator.className = 'status-indicator status-stopped';
            text.textContent = 'Backend: Stopped';
        }
    } catch (error) {
        const indicator = document.querySelector('.status-indicator');
        const text = document.querySelector('.status-text');
        indicator.className = 'status-indicator status-stopped';
        text.textContent = 'Backend: Stopped';
    }
}

async function stopServer() {
    if (!confirm('Stop the backend server? The page will become unresponsive.')) {
        return;
    }
    
    const btn = document.getElementById('server-stop-btn');
    btn.disabled = true;
    btn.textContent = 'Stopping...';
    
    try {
        // Try to stop the server
        await fetch('/api/server/stop', { method: 'POST' });
        
        // Wait a moment for the server to actually stop
        await new Promise(resolve => setTimeout(resolve, 1000));
        
        // Try to check if server is still running
        try {
            await fetch('/api/server/status');
            // If we get here, server is still running
            showError('Server is still running. Please stop it manually.');
            btn.disabled = false;
            btn.textContent = 'Stop Backend';
        } catch (error) {
            // Server is stopped
            const indicator = document.querySelector('.status-indicator');
            const text = document.querySelector('.status-text');
            
            indicator.className = 'status-indicator status-stopped';
            text.textContent = 'Backend: Stopped';
            btn.textContent = 'Backend Stopped';
            
            showError('Backend server stopped. Refresh the page to restart.');
        }
    } catch (error) {
        // Fetch failed, which means server stopped
        const indicator = document.querySelector('.status-indicator');
        const text = document.querySelector('.status-text');
        
        indicator.className = 'status-indicator status-stopped';
        text.textContent = 'Backend: Stopped';
        btn.textContent = 'Backend Stopped';
        
        showError('Backend server stopped. Refresh the page to restart.');
    }
}
