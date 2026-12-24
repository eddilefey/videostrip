// VideoStrip results page logic

document.addEventListener('DOMContentLoaded', loadResults);

async function loadResults() {
    try {
        const response = await fetch(`/api/results/${jobId}`);
        
        if (!response.ok) {
            const error = await response.json();
            showError(error.error || 'Failed to load results');
            return;
        }
        
        const report = await response.json();
        
        renderSummary(report);
        renderTimeline(report);
        renderSegments(report);
        updateDownloadLinks();
        
    } catch (error) {
        showError('Failed to load results: ' + error.message);
    }
}

function showError(message) {
    const banner = document.getElementById('error-banner');
    banner.textContent = message;
    banner.style.display = 'block';
}

function renderSummary(report) {
    const content = document.getElementById('summary-content');
    content.innerHTML = `
        <div class="summary-grid">
            <div class="summary-item">
                <div class="summary-label">Source File</div>
                <div class="summary-value" style="font-size: 0.9rem;">${report.source_file}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Source Duration</div>
                <div class="summary-value">${report.source_duration_formatted}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Total Segments</div>
                <div class="summary-value">${report.total_segments}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Person Content</div>
                <div class="summary-value">${report.total_person_time_formatted}</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Output Size</div>
                <div class="summary-value">${report.output_size_gb} GB</div>
            </div>
            <div class="summary-item">
                <div class="summary-label">Buffer</div>
                <div class="summary-value">${report.buffer_seconds}s</div>
            </div>
        </div>
    `;
}

function renderTimeline(report) {
    const timelineBar = document.getElementById('timeline-bar');
    const duration = report.source_duration;
    
    if (!duration || duration <= 0) {
        timelineBar.innerHTML = '<p class="loading">No duration information</p>';
        return;
    }
    
    // Clear existing markers
    timelineBar.innerHTML = '';
    
    // Add segments as green markers
    report.segments.forEach((seg, i) => {
        const left = (seg.output_start / duration) * 100;
        const width = ((seg.output_end - seg.output_start) / duration) * 100;
        
        const marker = document.createElement('div');
        marker.className = 'timeline-marker';
        marker.style.left = left + '%';
        marker.style.width = width + '%';
        marker.title = `Segment ${seg.index}: ${seg.output_timecode_in} - ${seg.output_timecode_out}`;
        
        // Add hover tooltip
        marker.addEventListener('mouseenter', (e) => showTooltip(e, seg));
        marker.addEventListener('mouseleave', hideTooltip);
        
        timelineBar.appendChild(marker);
    });
}

function showTooltip(event, segment) {
    const tooltip = document.getElementById('timeline-tooltip');
    tooltip.innerHTML = `
        <strong>Segment ${segment.index}</strong><br>
        In: ${segment.output_timecode_in}<br>
        Out: ${segment.output_timecode_out}<br>
        Duration: ${segment.duration_formatted}
    `;
    tooltip.style.display = 'block';
    tooltip.style.left = event.pageX + 10 + 'px';
    tooltip.style.top = event.pageY - 60 + 'px';
}

function hideTooltip() {
    document.getElementById('timeline-tooltip').style.display = 'none';
}

function renderSegments(report) {
    const tbody = document.getElementById('segments-tbody');
    
    if (!report.segments || report.segments.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" class="loading">No segments detected</td></tr>';
        return;
    }
    
    tbody.innerHTML = report.segments.map(seg => `
        <tr>
            <td>${seg.index}</td>
            <td>${seg.output_timecode_in}</td>
            <td>${seg.output_timecode_out}</td>
            <td>${seg.duration_formatted}</td>
            <td>${seg.detected_timecode_in} - ${seg.detected_timecode_out}</td>
        </tr>
    `).join('');
}

function updateDownloadLinks() {
    document.getElementById('download-video-btn').href = `/api/download/${jobId}/video`;
    document.getElementById('download-annotated-btn').href = `/api/download/${jobId}/annotated`;
    document.getElementById('download-edge-annotated-btn').href = `/api/download/${jobId}/edge_annotated`;
    document.getElementById('download-json-btn').href = `/api/download/${jobId}/timecodes.json`;
    document.getElementById('download-txt-btn').href = `/api/download/${jobId}/timecodes.txt`;
}
