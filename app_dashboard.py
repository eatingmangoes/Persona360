from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Body, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from typing import Annotated, List
import os, secrets, tempfile, zipfile, pandas as pd, io, csv, json, base64, sqlite3
import core_logic as core

app = FastAPI()
security = HTTPBasic()

# --- HTML FRONTEND (FULL) ---
html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Personality AI Dashboard</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f6f8; margin: 0; padding: 20px; color: #333; }
        
        /* Container & Layout */
        .container { max-width: 1250px; margin: 0 auto; background: white; border-radius: 12px; padding: 30px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); display: none; }
        
        /* Tabs */
        .tabs { display: flex; border-bottom: 2px solid #ecf0f1; margin-bottom: 25px; }
        .tab { padding: 12px 25px; cursor: pointer; font-weight: 600; color: #7f8c8d; border-bottom: 3px solid transparent; transition: all 0.3s ease; }
        .tab:hover { color: #2980b9; }
        .tab.active { border-bottom-color: #2980b9; color: #2980b9; }
        .tab-content { display: none; animation: fadeIn 0.3s; }
        .tab-content.active { display: block; }
        @keyframes fadeIn { from { opacity:0; } to { opacity:1; } }

        /* Forms & Inputs */
        input, button, select { padding: 10px 12px; margin: 5px 0; border: 1px solid #ddd; border-radius: 6px; font-size: 14px; box-sizing: border-box; }
        input:focus, select:focus { outline: none; border-color: #3498db; }
        
        /* Tables */
        table { width: 100%; border-collapse: collapse; margin-top: 15px; }
        th, td { padding: 12px 15px; border-bottom: 1px solid #eee; text-align: left; vertical-align: middle; }
        th { background-color: #f8f9fa; color: #555; text-transform: uppercase; font-size: 0.85em; letter-spacing: 0.5px; }
        tr:hover { background-color: #fbfbfb; }

        /* Badges */
        .score-badge { display: inline-block; width: 30px; height: 30px; line-height: 30px; border-radius: 6px; text-align: center; color: white; font-weight: bold; font-size: 0.9em; }
        .p1,.p2,.p3 { background-color: #e74c3c; } 
        .p4,.p5,.p6,.p7 { background-color: #f39c12; } 
        .p8,.p9,.p10 { background-color: #27ae60; }
        
        .verified-badge { background-color: #27ae60; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.7em; margin-left: 5px; font-weight: bold; }

        /* Buttons */
        .btn-primary { background-color: #2980b9; color: white; border: none; cursor: pointer; }
        .btn-primary:hover { background-color: #1f618d; }
        .btn-danger { background-color: #c0392b; color: white; border: none; cursor: pointer; }
        .btn-success { background-color: #27ae60; color: white; border: none; cursor: pointer; }
        .btn-secondary { background-color: #95a5a6; color: white; border: none; cursor: pointer; }
        .download-feat-btn { background-color: #8e44ad; color: white; border: none; padding: 8px 15px; border-radius: 4px; cursor: pointer; float: right; margin-bottom: 10px; font-size: 0.9em; }

        /* Modal */
        .modal { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background-color: rgba(0,0,0,0.6); z-index: 1000; backdrop-filter: blur(2px); }
        .modal-content { background-color: white; width: 90%; max-width: 1100px; margin: 40px auto; padding: 30px; border-radius: 12px; max-height: 85vh; overflow-y: auto; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
        
        /* Login Screen */
        .login-overlay { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(44, 62, 80, 0.9); z-index: 2000; display: flex; justify-content: center; align-items: center; }
        .login-box { background: white; padding: 40px 50px; border-radius: 12px; width: 350px; text-align: center; box-shadow: 0 15px 35px rgba(0,0,0,0.2); }
        
        /* Helper Classes */
        .admin-edit-row input { width: 60px; text-align: center; font-weight: bold; border: 2px solid #eee; }
        .admin-edit-row select { width: 100%; }
        .config-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 15px; margin-top: 15px; }
        .config-item { background: #fff; padding: 15px; border-radius: 8px; border: 1px solid #eee; box-shadow: 0 2px 5px rgba(0,0,0,0.02); }
        .toggle-container { background-color: #e8f6f3; padding: 15px; border-radius: 8px; border: 1px solid #d1f2eb; margin: 15px 0; }
        .pagination { display: flex; justify-content: center; gap: 15px; margin-top: 25px; align-items: center; }
        .filter-bar { display: flex; gap: 15px; background: #fff; padding: 20px; border-radius: 8px; border: 1px solid #eee; align-items: flex-end; margin-bottom: 20px; flex-wrap: wrap; }
        .file-input-group { display: flex; gap: 20px; margin-bottom: 15px; }
        .file-input-item { flex: 1; background: #fafafa; padding: 20px; border-radius: 8px; border: 2px dashed #ddd; text-align: center; }
    </style>
</head>
<body>

    <!-- LOGIN SCREEN -->
    <div id="loginScreen" class="login-overlay">
        <div class="login-box">
            <h2 style="color:#2c3e50; margin-bottom:25px;">Personality AI</h2>
            <input type="text" id="username" placeholder="Username" style="width:100%; padding:12px;">
            <input type="password" id="password" placeholder="Password" style="width:100%; padding:12px;">
            <button onclick="performLogin()" class="btn-primary" style="width:100%; padding:12px; margin-top:15px; font-weight:bold;">Sign In</button>
            <p id="loginError" style="color:#e74c3c; margin-top:15px; font-size:0.9em;"></p>
        </div>
    </div>
    
    <!-- MAIN DASHBOARD -->
    <div id="mainApp" class="container">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:30px;">
            <h2 style="margin:0; color:#2c3e50;">Analysis Dashboard <span id="roleBadge" style="font-size:0.5em; background:#eee; padding:4px 10px; border-radius:12px; vertical-align:middle;"></span></h2>
            <button onclick="location.reload()" class="btn-secondary">Logout</button>
        </div>

        <div class="tabs">
            <div class="tab active" onclick="switchTab('history')"><i class="fas fa-history"></i> History</div>
            <div class="tab" onclick="switchTab('upload')"><i class="fas fa-upload"></i> New Batch</div>
            <div class="tab admin-only" onclick="switchTab('keys')" style="display:none;"><i class="fas fa-key"></i> API Keys</div>
            <div class="tab admin-only" onclick="switchTab('settings')" style="display:none;"><i class="fas fa-cogs"></i> Settings</div>
        </div>

        <!-- HISTORY TAB -->
        <div id="history" class="tab-content active">
            <div class="filter-bar">
                <div><label style="font-weight:bold; font-size:0.85em;">Start Date</label><br><input type="date" id="startDate"></div>
                <div><label style="font-weight:bold; font-size:0.85em;">End Date</label><br><input type="date" id="endDate"></div>
                <div style="flex-grow:1;"><label style="font-weight:bold; font-size:0.85em;">Search Filename</label><br><input type="text" id="searchInput" placeholder="Search..." style="width:100%;"></div>
                <button onclick="currPage=1; loadHistory()" class="btn-primary" style="height:42px;">Apply Filters</button>
            </div>

            <div style="display:flex; gap:10px; margin-bottom:15px;">
                <button onclick="downloadBatchCSV()" style="background:#fff; border:1px solid #2980b9; color:#2980b9; font-weight:bold;">Export Selected CSV</button>
                <button onclick="downloadBatchFeatures()" style="background:#fff; border:1px solid #8e44ad; color:#8e44ad; font-weight:bold;">Export Selected Features</button>
                <div style="flex-grow:1;"></div>
                <button onclick="loadHistory()" class="btn-primary">Refresh List</button>
            </div>

            <table id="historyTable">
                <thead>
                    <tr>
                        <th style="width:40px;"><input type="checkbox" id="selectAll" onclick="toggleSelectAll()"></th>
                        <th>ID</th>
                        <th>Time</th>
                        <th>Status</th>
                        <th>File</th>
                        <th>Scores (Preview)</th>
                        <th>Action</th>
                    </tr>
                </thead>
                <tbody id="historyBody"></tbody>
            </table>
            
            <div class="pagination">
                <button id="prevBtn" onclick="changePage(-1)" class="btn-secondary">Previous</button>
                <span id="pageInfo" style="font-weight:bold;">Page 1</span>
                <button id="nextBtn" onclick="changePage(1)" class="btn-secondary">Next</button>
            </div>
        </div>

        <!-- UPLOAD TAB -->
        <div id="upload" class="tab-content">
            <form id="batchForm">
                <div class="file-input-group">
                    <div class="file-input-item">
                        <i class="fas fa-file-archive" style="font-size:30px; color:#3498db; margin-bottom:10px;"></i><br>
                        <label><b>1. Media Files (Zip)</b></label><br>
                        <input type="file" name="zip_file" accept=".zip" required style="width:100%;">
                    </div>
                    <div class="file-input-item">
                        <i class="fas fa-file-csv" style="font-size:30px; color:#27ae60; margin-bottom:10px;"></i><br>
                        <label><b>2. Metadata (CSV)</b> <a href="/download_sample_csv" style="font-size:0.8em; color:#2980b9;">(Download Sample)</a></label><br>
                        <input type="file" name="csv_file" accept=".csv" style="width:100%;">
                    </div>
                </div>
                
                <div style="margin-top:20px; margin-bottom:20px;">
                    <label style="font-weight:bold; display:block; margin-bottom:5px;">Analysis Mode:</label>
                    <select id="modeSelect" name="mode" style="width:100%; padding:12px; border:1px solid #3498db; border-radius:6px; font-weight:bold;">
                        <option value="audio">Audio Only (Fastest)</option>
                        <option value="video">Video Only (Visual Behavior)</option>
                        <option value="multimodal">Multimodal (Audio + Video)</option>
                    </select>
                </div>

                <button type="submit" id="uploadBtn" class="btn-primary" style="width:100%; padding:15px; font-size:1.1em;">Start Batch Processing</button>
            </form>
        </div>

        <!-- API KEYS TAB (Admin Only) -->
        <div id="keys" class="tab-content">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:20px;">
                <h4 style="margin:0;">API Key Management</h4>
                <div style="display:flex; gap:10px;">
                    <input type="text" id="keyOwner" placeholder="Client Name" style="width:200px;">
                    <button onclick="createKey()" class="btn-success">Generate New Key</button>
                </div>
            </div>
            <table id="keysTable">
                <thead><tr><th>ID</th><th>Owner</th><th>Key (Hidden)</th><th>Created At</th><th>Status</th><th>Action</th></tr></thead>
                <tbody id="keysBody"></tbody>
            </table>
        </div>

        <!-- SETTINGS TAB (Admin Only) -->
        <div id="settings" class="tab-content">
            <div style="background:#fff8e1; padding:20px; border-radius:8px; border:1px solid #ffeeba; margin-bottom:30px;">
                <h4 style="margin-top:0; color:#856404;"><i class="fas fa-brain"></i> Model Retraining</h4>
                <p style="font-size:0.9em; margin-bottom:15px;">Fine-tune XGBoost models using verified human corrections. This process runs in the background.</p>
                <div style="display:flex; gap:10px;">
                    <button onclick="triggerRetrain()" style="background:#d35400; color:white; border:none; padding:10px 20px; border-radius:6px; cursor:pointer;">Start Retraining</button>
                    <button onclick="triggerRollback()" style="background:#7f8c8d; color:white; border:none; padding:10px 20px; border-radius:6px; cursor:pointer;">Undo Last Retrain</button>
                </div>
                <div id="retrainLogs" style="margin-top:15px; background:white; padding:15px; border-radius:6px; max-height:150px; overflow-y:auto; font-family:monospace; font-size:0.85em; border:1px solid #eee;"></div>
            </div>
            
            <h4 style="margin-bottom:15px;">Global Source Configuration</h4>
            <div id="configGrid" class="config-grid"></div>
            <button onclick="saveConfig()" class="btn-success" style="width:auto; margin-top:25px; padding:12px 30px;">Save Configuration</button>
        </div>
    </div>
    
    <!-- DETAIL MODAL -->
    <div id="detailModal" class="modal">
        <div class="modal-content">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:20px;">
                <h3 id="modalTitle" style="margin:0;">Details</h3>
                <span onclick="document.getElementById('detailModal').style.display='none'" style="cursor:pointer; font-size:24px; color:#aaa;">&times;</span>
            </div>
            
            <div style="display:flex; justify-content:space-between; align-items:center; background:#f8f9fa; padding:15px; border-radius:8px; margin-bottom:20px;">
                <div>
                    <strong>Scripted Probability (RNS):</strong> <span id="modalRnsDisplay" style="font-size:1.2em; color:#2c3e50;"></span>
                </div>
                <button id="featBtn" class="download-feat-btn" onclick="">Download Features (JSON)</button>
            </div>

            <form id="correctionForm">
                <!-- RNS Correction Slider (Admin Only) -->
                <div id="rnsEditContainer" style="display:none; margin-bottom:25px; border-bottom:1px solid #eee; padding-bottom:20px;">
                    <label><strong>Correct RNS Probability:</strong></label>
                    <div style="display:flex; align-items:center; gap:15px; margin-top:10px;">
                        <input type="range" id="rnsSlider" min="0" max="100" step="1" oninput="document.getElementById('rnsVal').innerText = this.value + '%'" style="flex-grow:1;">
                        <span id="rnsVal" style="font-weight:bold; color:#2980b9; width:50px;"></span>
                    </div>
                </div>

                <table id="modalTable">
                    <thead id="modalHeader"></thead>
                    <tbody id="modalBody"></tbody>
                </table>
                
                <div id="adminControls" style="display:none; text-align:right; margin-top:25px; border-top:1px solid #eee; padding-top:20px;">
                    <button type="button" onclick="saveCorrections()" class="btn-success" style="font-weight:bold; padding:12px 30px;">SAVE HUMAN CORRECTIONS</button>
                </div>
            </form>
        </div>
    </div>
<script>
        let CURRENT_ROLE = null;
        let AUTH_HEADER = null;
        let CURRENT_RECORD_ID = null;
        let currPage = 1;
        let totalPages = 1;
        const ALL_TRAITS = ['A','B','C','E','F','G','H','I','L','M','N','O','Q1','Q2','Q3','Q4'];

        async function performLogin() {
            const u = document.getElementById('username').value;
            const p = document.getElementById('password').value;
            const creds = btoa(u + ":" + p);
            try {
                const res = await fetch('/auth-check', { headers: { 'Authorization': 'Basic ' + creds } });
                if(res.ok) {
                    const data = await res.json();
                    CURRENT_ROLE = data.role;
                    AUTH_HEADER = 'Basic ' + creds;
                    document.getElementById('loginScreen').style.display = 'none';
                    document.getElementById('mainApp').style.display = 'block';
                    document.getElementById('roleBadge').innerText = CURRENT_ROLE.toUpperCase();
                    
                    if(CURRENT_ROLE === 'admin') {
                        document.querySelectorAll('.admin-only').forEach(el => el.style.display = 'block');
                        loadConfig();
                        loadKeys();
                    }
                    loadHistory();
                } else document.getElementById('loginError').innerText = "Invalid credentials";
            } catch(e) { document.getElementById('loginError').innerText = "Server Error"; }
        }

        function switchTab(tabId) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelector(`.tab[onclick="switchTab('${tabId}')"]`).classList.add('active');
            document.getElementById(tabId).classList.add('active');
        }

        // --- KEYS TAB ---
        async function loadKeys() {
            const res = await fetch('/api_keys', { headers: { 'Authorization': AUTH_HEADER } });
            const data = await res.json();
            const tbody = document.getElementById('keysBody');
            tbody.innerHTML = '';
            data.forEach(k => {
                const status = k.is_active ? '<span style="color:green; font-weight:bold;">Active</span>' : '<span style="color:red">Revoked</span>';
                const action = k.is_active ? `<button onclick="revokeKey(${k.id})" class="btn-danger" style="padding:4px 10px; font-size:0.8em;">Revoke</button>` : '';
                tbody.innerHTML += `<tr><td>${k.id}</td><td>${k.owner_name}</td><td><code style="background:#eee; padding:2px;">${k.key_value.substring(0,8)}...</code></td><td>${k.created_at}</td><td>${status}</td><td>${action}</td></tr>`;
            });
        }

        async function createKey() {
            const owner = document.getElementById('keyOwner').value;
            if(!owner) return alert("Enter Client Name");
            const res = await fetch('/api_keys', { 
                method: 'POST', 
                headers: { 'Authorization': AUTH_HEADER, 'Content-Type': 'application/json' },
                body: JSON.stringify({ owner: owner })
            });
            const data = await res.json();
            alert("API Key Created: " + data.key);
            loadKeys();
        }

        async function revokeKey(id) {
            if(!confirm("Revoke this key? Apps using it will stop working.")) return;
            await fetch(`/api_keys/${id}`, { method: 'DELETE', headers: { 'Authorization': AUTH_HEADER } });
            loadKeys();
        }

        // --- CONFIG & RETRAIN ---
        async function loadConfig() {
            // Load Map
            const res = await fetch('/get_config', { headers: { 'Authorization': AUTH_HEADER } });
            const map = await res.json();
            const grid = document.getElementById('configGrid');
            grid.innerHTML = '';
            ALL_TRAITS.forEach(t => {
                const val = map[t] || 'Assessor';
                grid.innerHTML += `
                    <div class="config-item">
                        <strong>Trait ${t}</strong><br>
                        <select id="cfg_${t}" style="width:100%; margin-top:5px;">
                            <option value="Assessor" ${val==='Assessor'?'selected':''}>Assessor</option>
                            <option value="Self" ${val==='Self'?'selected':''}>Self</option>
                            <option value="Latent" ${val==='Latent'?'selected':''}>Latent</option>
                        </select>
                    </div>`;
            });

            // Load Logs
            const logRes = await fetch('/system_logs', { headers: { 'Authorization': AUTH_HEADER } });
            const logs = await logRes.json();
            const logDiv = document.getElementById('retrainLogs');
            logDiv.innerHTML = '';
            if(logs.length === 0) logDiv.innerHTML = '<div style="color:#777; font-style:italic;">No recent activity.</div>';
            logs.forEach(l => {
                logDiv.innerHTML += `<div style="border-bottom:1px solid #eee; padding:8px 0;">
                    <span style="color:#777; font-size:0.9em;">${l.timestamp}</span><br>
                    <strong>${l.event}</strong>: ${l.details}
                </div>`;
            });
        }

        async function saveConfig() {
            const newMap = {};
            ALL_TRAITS.forEach(t => newMap[t] = document.getElementById(`cfg_${t}`).value);
            await fetch('/update_config', {
                method: 'POST',
                headers: { 'Authorization': AUTH_HEADER, 'Content-Type': 'application/json' },
                body: JSON.stringify(newMap)
            });
            alert("Configuration Saved!");
        }

        async function triggerRetrain() {
            if(!confirm("Start retraining process? This uses verified records to update the models.")) return;
            const res = await fetch('/trigger_retrain', { method: 'POST', headers: { 'Authorization': AUTH_HEADER } });
            const d = await res.json();
            alert(d.message);
            setTimeout(loadConfig, 2000); // Refresh logs after a delay
        }

        async function triggerRollback() {
            if(!confirm("Revert to previous model version? This cannot be undone.")) return;
            const res = await fetch('/trigger_rollback', { method: 'POST', headers: { 'Authorization': AUTH_HEADER } });
            const d = await res.json();
            alert(d.message);
            setTimeout(loadConfig, 2000);
        }

        // --- BATCH UPLOAD ---
        document.getElementById('batchForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const btn = document.getElementById('uploadBtn');
            btn.disabled = true; btn.innerText = "Processing Batch...";
            
            const formData = new FormData(e.target);
            try {
                const res = await fetch('/predict_batch', { method:'POST', headers:{'Authorization': AUTH_HEADER}, body:formData });
                if(res.ok) { 
                    const d = await res.json();
                    alert(`Batch Started! Found ${d.count} files.`); 
                    loadHistory(); 
                    e.target.reset(); 
                } else alert("Error starting batch");
            } catch(e) { alert("Upload Failed"); }
            finally { btn.disabled = false; btn.innerText = "Start Batch"; }
        });

        // --- HISTORY TABLE ---
        function toggleSelectAll() {
            const master = document.getElementById('selectAll').checked;
            document.querySelectorAll('.row-checkbox').forEach(cb => cb.checked = master);
        }

        async function loadHistory() {
            const search = document.getElementById('searchInput').value;
            const start = document.getElementById('startDate').value;
            const end = document.getElementById('endDate').value;
            
            let url = `/history?page=${currPage}&search=${search}`;
            if(start) url += `&start_date=${start}`;
            if(end) url += `&end_date=${end}`;

            const res = await fetch(url, { headers: {'Authorization': AUTH_HEADER} });
            const data = await res.json();
            const tbody = document.getElementById('historyBody');
            tbody.innerHTML = '';
            
            data.items.forEach(row => {
                let scores = '-';
                const final = row.corrected_scores || row.final_scores;
                if(row.status === 'Completed' && final) {
                    // Show just the first 5 traits as a preview
                    scores = Object.keys(final).slice(0,5).map(k=>`<span style="font-weight:bold; color:#555;">${k}:</span> ${final[k]}`).join(', ') + '...';
                }
                
                let statusHtml = row.status;
                if(row.status === 'Completed') statusHtml = '<span style="color:green; font-weight:bold;">Completed</span>';
                if(row.status === 'Processing') statusHtml = '<span style="color:orange; font-weight:bold;">Processing...</span>';
                if(row.status === 'Failed') statusHtml = '<span style="color:red; font-weight:bold;">Failed</span>';
                
                if(row.is_verified) statusHtml += ' <span class="verified-badge">VERIFIED</span>';
                
                const btn = row.status === 'Completed' ? `<button onclick='showDetails(${JSON.stringify(row)})' class="btn-primary" style="padding:5px 12px; font-size:0.85em;">View Results</button>` : '';
                
                tbody.innerHTML += `
                    <tr>
                        <td><input type="checkbox" class="row-checkbox" value="${row.id}"></td>
                        <td>${row.id}</td>
                        <td>${row.timestamp}</td>
                        <td>${statusHtml}</td>
                        <td>${row.filename}</td>
                        <td>${scores}</td>
                        <td>${btn}</td>
                    </tr>`;
            });

            totalPages = data.total_pages;
            document.getElementById('pageInfo').innerText = `Page ${data.page} of ${data.total_pages}`;
            document.getElementById('prevBtn').disabled = (data.page === 1);
            document.getElementById('nextBtn').disabled = (data.page === data.total_pages);
        }
        
        function changePage(delta) {
            if (currPage + delta > 0 && currPage + delta <= totalPages) {
                currPage += delta;
                loadHistory();
            }
        }

        function getSelectedIds() {
            return Array.from(document.querySelectorAll('.row-checkbox:checked')).map(cb => cb.value);
        }

        async function downloadBatchCSV() {
            const ids = getSelectedIds();
            const url = new URL('/export_csv', window.location.origin);
            url.searchParams.append('auth', btoa(document.getElementById('username').value+":"+document.getElementById('password').value));
            ids.forEach(id => url.searchParams.append('ids', id));
            window.location.href = url.toString();
        }

        async function downloadBatchFeatures() {
            const ids = getSelectedIds();
            if(ids.length === 0) return alert("Select at least one record.");
            const url = new URL('/download_features_batch', window.location.origin);
            url.searchParams.append('auth', btoa(document.getElementById('username').value+":"+document.getElementById('password').value));
            ids.forEach(id => url.searchParams.append('ids', id));
            window.location.href = url.toString();
        }

        // --- DETAILS POPUP ---
        function showDetails(item) {
            CURRENT_RECORD_ID = item.id;
            document.getElementById('detailModal').style.display = 'block';
            document.getElementById('modalTitle').innerText = item.filename;
            
            const featBtn = document.getElementById('featBtn');
            featBtn.onclick = function() { 
                window.location.href = `/features/${item.id}?auth=${btoa(document.getElementById('username').value+":"+document.getElementById('password').value)}`; 
            };
            
            // Handle RNS
            const rnsVal = (item.corrected_rns !== null ? item.corrected_rns : item.rns_prob) * 100;
            document.getElementById('modalRnsDisplay').innerText = `${rnsVal.toFixed(1)}%`;
            
            if(CURRENT_ROLE === 'admin') {
                document.getElementById('adminControls').style.display = 'block';
                document.getElementById('rnsEditContainer').style.display = 'block';
                document.getElementById('rnsSlider').value = Math.round(rnsVal);
                document.getElementById('rnsVal').innerText = Math.round(rnsVal) + "%";
            } else {
                document.getElementById('adminControls').style.display = 'none';
                document.getElementById('rnsEditContainer').style.display = 'none';
            }

            // Generate Table
            const head = document.getElementById('modalHeader');
            let headerHTML = '<th>Trait</th>';
            if (CURRENT_ROLE === 'admin') {
                headerHTML += '<th>Self</th><th>Assessor</th><th>Latent</th><th>FINAL (EDIT)</th><th>SOURCE (EDIT)</th>';
            } else {
                headerHTML += '<th>Score</th><th>Rationale</th>';
            }
            head.innerHTML = headerHTML;

            const tbody = document.getElementById('modalBody');
            tbody.innerHTML = '';
            
            const finalScores = item.corrected_scores || item.final_scores;
            const overrides = item.source_overrides || {};
            
            ALL_TRAITS.forEach(t => {
                const comp = item.full_details.Composite[t];
                const currentSource = overrides[t] || comp.source;
                const currentScore = finalScores[t];
                let html = `<td><strong>${t}</strong></td>`;
                
                if (CURRENT_ROLE === 'admin') {
                    // ADMIN VIEW (Editor)
                    const s_self = item.full_details.Self[t] || '-';
                    const s_asse = item.full_details.Assessor[t] || '-';
                    const s_late = item.full_details.Latent[t] || '-';
                    
                    html += `<td style="color:#7f8c8d">${s_self}</td>
                             <td style="color:#7f8c8d">${s_asse}</td>
                             <td style="color:#7f8c8d">${s_late}</td>
                             <td class="admin-edit-row">
                                <input type="number" min="1" max="10" id="score_${t}" value="${currentScore}">
                             </td>
                             <td class="admin-edit-row">
                                <select id="source_${t}">
                                    <option value="Assessor" ${currentSource==='Assessor'?'selected':''}>Assessor</option>
                                    <option value="Self" ${currentSource==='Self'?'selected':''}>Self</option>
                                    <option value="Latent" ${currentSource==='Latent'?'selected':''}>Latent</option>
                                </select>
                             </td>`;
                } else {
                    // CLIENT VIEW (Read Only)
                    html += `<td><span class="score-badge p${currentScore}">${currentScore}</span></td>
                             <td style="font-size:0.9em; color:#555;">${comp.rationale}</td>`;
                }
                tbody.innerHTML += `<tr>${html}</tr>`;
            });
        }

        async function saveCorrections() {
            const updates = { scores: {}, sources: {}, rns: null };
            ALL_TRAITS.forEach(t => {
                updates.scores[t] = parseInt(document.getElementById(`score_${t}`).value);
                updates.sources[t] = document.getElementById(`source_${t}`).value;
            });
            updates.rns = parseInt(document.getElementById('rnsSlider').value) / 100.0;

            await fetch(`/correct_record/${CURRENT_RECORD_ID}`, {
                method: 'POST',
                headers: { 'Authorization': AUTH_HEADER, 'Content-Type': 'application/json' },
                body: JSON.stringify(updates)
            });
            alert("Corrections Saved! Database updated.");
            document.getElementById('detailModal').style.display = 'none';
            loadHistory();
        }
    </script>
</body>
</html>
"""

# --- FASTAPI STARTUP ---
@app.on_event("startup")
async def startup():
    core.load_models()

def auth_user(c: Annotated[HTTPBasicCredentials, Depends(security)]):
    users = {"client": "client123", "admin": "admin123"}
    if c.username in users and users[c.username] == c.password: return c.username
    raise HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Basic"})

@app.get("/", response_class=HTMLResponse)
async def root(): return html_content

@app.get("/auth-check")
async def check(u=Depends(auth_user)): return {"status": "ok", "role": u}

if __name__ == "__main__":
    import uvicorn
    cert = "/home/shanmukha/Audio_Hope_This_Works_v1/certs/fullchain.pem"
    key = "/home/shanmukha/Audio_Hope_This_Works_v1/certs/privkey.pem"
    if os.path.exists(cert): uvicorn.run(app, host="0.0.0.0", port=2283, ssl_certfile=cert, ssl_keyfile=key)
    else: uvicorn.run(app, host="0.0.0.0", port=2283)