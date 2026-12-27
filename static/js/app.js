/**
 * ============================================
 * سیستم مدیریت اسناد آتشنشانی کاشان
 * فایل اصلی جاوااسکریپت - نسخه نهایی
 * تاریخ: ۱۴۰۴/۱۱/۲۷
 * ============================================
 */

// ========== متغیرهای سراسری ==========
const selectedFiles = new Set();
let allFiles = [];
let statusPollingInterval = null;
let activeFilter = null; // =====新增=====

// ========== توابع کمکی ==========
function formatFileSize(bytes) {
    if (bytes === 0) return '۰ B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return (bytes / Math.pow(k, i)).toFixed(2) + ' ' + sizes[i];
}

function formatTimeAgo(isoDate) {
    const date = new Date(isoDate);
    const now = new Date();
    const diff = Math.floor((now - date) / 1000);
    if (diff < 60) return 'لحظاتی پیش';
    if (diff < 3600) return Math.floor(diff / 60) + ' دقیقه پیش';
    if (diff < 86400) return Math.floor(diff / 3600) + ' ساعت پیش';
    return Math.floor(diff / 86400) + ' روز پیش';
}

function getFileIcon(filename) {
    const ext = filename.split('.').pop().toLowerCase();
    const icons = {
        pdf: 'fa-file-pdf',
        docx: 'fa-file-word',
        doc: 'fa-file-word',
        txt: 'fa-file-alt',
        json: 'fa-file-code'
    };
    return icons[ext] || 'fa-file';
}

// ========== توابع ترجمه برای ۷ دامنه ==========
function getDocTypeText(type) {
    const types = {
        public: 'عمومی',
        basic_training: 'آموزشی پایه',
        operational: 'عملیاتی',
        standards: 'استانداردها',
        research: 'پژوهشی',
        restricted: 'محرمانه',
        administrative: 'اداری'
    };
    return types[type] || type;
}

function getPriorityText(priority) {
    const texts = {
        critical: 'بحرانی',
        important: 'مهم',
        normal: 'عادی'
    };
    return texts[priority] || 'عادی';
}

// ========== نوتیفیکیشن ==========
function showNotification(message, type = 'info', timeout = 5000) {
    let container = document.querySelector('.notification-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'notification-container';
        container.style.cssText = 'position:fixed; top:20px; left:20px; z-index:9999; display:flex; flex-direction:column; gap:10px;';
        document.body.appendChild(container);
    }
    const colors = { success: '#6FB98F', error: '#FF6B6B', warning: '#FF9A76', info: '#4A90E2' };
    const icons = { success: 'fa-check-circle', error: 'fa-exclamation-circle', warning: 'fa-exclamation-triangle', info: 'fa-info-circle' };
    const notification = document.createElement('div');
    notification.style.cssText = `
        background: white;
        border-radius: 12px;
        padding: 15px 20px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.15);
        border-right: 4px solid ${colors[type]};
        display: flex;
        align-items: center;
        gap: 12px;
        min-width: 300px;
        font-family: Vazir, sans-serif;
    `;
    notification.innerHTML = `
        <i class="fas ${icons[type]}" style="color: ${colors[type]}; font-size: 20px;"></i>
        <span style="flex:1;">${message}</span>
        <button class="close-notification" style="background:none; border:none; cursor:pointer;"><i class="fas fa-times"></i></button>
    `;
    container.appendChild(notification);
    notification.querySelector('.close-notification').onclick = () => notification.remove();
    if (timeout) setTimeout(() => notification.remove(), timeout);
}

// ========== لودینگ ==========
function showLoading() {
    let loader = document.getElementById('global-loader');
    if (!loader) {
        loader = document.createElement('div');
        loader.id = 'global-loader';
        loader.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(255,255,255,0.8);
            backdrop-filter: blur(3px);
            z-index: 10000;
            display: flex;
            align-items: center;
            justify-content: center;
        `;
        loader.innerHTML = '<div style="width:50px; height:50px; border:4px solid #f3f3f3; border-top:4px solid #4A90E2; border-radius:50%; animation:spin 1s linear infinite;"></div>';
        document.body.appendChild(loader);
    }
    loader.style.display = 'flex';
}
function hideLoading() {
    const loader = document.getElementById('global-loader');
    if (loader) loader.style.display = 'none';
}

// ========== بارگذاری لیست فایل‌ها ==========
async function loadRecentFiles() {
    // اگر فیلتر فعال است، ابتدا آن را لغو می‌کنیم (دکمه ریست جداگانه دارد، ولی اینجا برای امنیت)
    if (activeFilter) {
        activeFilter = null;
        const resetBtn = document.getElementById('reset-filter-btn');
        if (resetBtn) resetBtn.remove();
    }
    try {
        const response = await fetch('/api/files');
        const data = await response.json();
        if (data.success) {
            allFiles = data.files || [];
            renderFilesList(allFiles);
            updateStats(allFiles);
            updateSelectedCount();
        }
    } catch (error) {
        console.error('خطا در بارگذاری فایل‌ها:', error);
        showNotification('خطا در ارتباط با سرور', 'error');
    }
}

// ========== رندر لیست فایل‌ها با دکمه جزئیات ==========
function renderFilesList(files) {
    const filesList = document.getElementById('files-list');
    const noFilesMsg = document.getElementById('no-files-message');
    if (!filesList) return;
    if (!files || files.length === 0) {
        filesList.innerHTML = '';
        if (noFilesMsg) noFilesMsg.style.display = 'block';
        return;
    }
    if (noFilesMsg) noFilesMsg.style.display = 'none';
    filesList.innerHTML = files.map(file => {
        const isSelected = selectedFiles.has(file.name);
        const status = file.status || { status: 'pending', progress: 0, message: '' };
        const statusClass = status.status === 'completed' ? 'completed' : status.status === 'failed' ? 'failed' : 'processing';
        let statusText = status.status === 'completed' ? 'تکمیل' : status.status === 'failed' ? 'ناموفق' : 'در حال پردازش';
        if (status.message) statusText += ` - ${status.message}`;
        return `
            <div class="file-item" data-filename="${file.name}">
                <div class="file-info">
                    <input type="checkbox" class="file-checkbox" data-filename="${file.name}" ${isSelected ? 'checked' : ''}>
                    <div class="file-icon"><i class="fas ${getFileIcon(file.name)}"></i></div>
                    <div class="file-details">
                        <span class="file-name">${file.name}</span>
                        <div class="file-meta">
                            <span><i class="fas fa-database"></i> ${formatFileSize(file.size_mb * 1024 * 1024)}</span>
                            <span><i class="fas fa-clock"></i> ${formatTimeAgo(file.upload_time)}</span>
                            <span class="status-badge status-${statusClass}">${statusText}</span>
                            ${status.status === 'processing' ? `<div class="progress-bar" style="width:100px;"><div class="progress-fill" style="width:${status.progress || 0}%;"></div></div>` : ''}
                        </div>
                    </div>
                </div>
                <div class="file-actions">
                    <button class="file-action-btn process-file-btn" title="پردازش" data-filename="${file.name}"><i class="fas fa-play"></i></button>
                    <button class="file-action-btn edit-classification-btn" title="ویرایش دسته‌بندی" data-filename="${file.name}"><i class="fas fa-edit"></i></button>
                    <button class="file-action-btn view-report-btn" title="مشاهده گزارش" data-filename="${file.name}"><i class="fas fa-file-alt"></i></button>
                    <button class="file-action-btn delete-file-btn" title="حذف" data-filename="${file.name}"><i class="fas fa-trash"></i></button>
                    <button class="file-action-btn details-file-btn" title="جزئیات و ویرایش" data-filename="${file.name}"><i class="fas fa-info-circle"></i></button>
                </div>
            </div>
        `;
    }).join('');
    attachFileActionEvents();
}

function attachFileActionEvents() {
    document.querySelectorAll('.process-file-btn').forEach(btn => {
        btn.removeEventListener('click', handleProcessFile);
        btn.addEventListener('click', handleProcessFile);
    });
    document.querySelectorAll('.delete-file-btn').forEach(btn => {
        btn.removeEventListener('click', handleDeleteFile);
        btn.addEventListener('click', handleDeleteFile);
    });
    document.querySelectorAll('.view-report-btn').forEach(btn => {
        btn.removeEventListener('click', handleViewReport);
        btn.addEventListener('click', handleViewReport);
    });
    document.querySelectorAll('.edit-classification-btn').forEach(btn => {
        btn.removeEventListener('click', handleEditClassification);
        btn.addEventListener('click', handleEditClassification);
    });
    document.querySelectorAll('.details-file-btn').forEach(btn => {
        btn.removeEventListener('click', handleDetails);
        btn.addEventListener('click', handleDetails);
    });
    document.querySelectorAll('.file-checkbox').forEach(cb => {
        cb.removeEventListener('change', handleCheckboxChange);
        cb.addEventListener('change', handleCheckboxChange);
    });
}

// ========== هندلر جدید برای نمایش جزئیات و ویرایش درجا ==========
async function handleDetails(e) {
    const btn = e.currentTarget;
    const filename = btn.dataset.filename;
    const fileItem = btn.closest('.file-item');
    let existingPanel = document.getElementById(`details-panel-${filename}`);
    
    if (existingPanel) {
        existingPanel.remove();
        return;
    }
    
    const panel = document.createElement('div');
    panel.id = `details-panel-${filename}`;
    panel.className = 'file-details-panel';
    panel.style.cssText = 'background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px; padding: 15px; margin-top: 10px; margin-bottom: 10px;';
    panel.innerHTML = '<div style="text-align:center; padding:20px;">در حال بارگذاری اطلاعات...</div>';
    fileItem.insertAdjacentElement('afterend', panel);
    
    try {
        const [metaRes, resultsRes] = await Promise.all([
            fetch(`/api/classification/${encodeURIComponent(filename)}`),
            fetch(`/api/results/${encodeURIComponent(filename)}`)
        ]);
        const metaData = await metaRes.json();
        const resultsData = await resultsRes.json();
        if (!metaData.success) throw new Error(metaData.error);
        const meta = metaData.metadata;
        const chunks = resultsData.results?.final_chunks || [];
        
        panel.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <h4 style="margin: 0;">ویرایش دسته‌بندی: ${filename}</h4>
                <button class="close-panel-btn" style="background: none; border: none; font-size: 20px; cursor: pointer;">&times;</button>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 20px;">
                <div><label>دامنه (Domain):</label><br>
                    <select id="edit-domain-${filename}" class="form-control-sm">
                        <option value="public" ${meta.domain === 'public' ? 'selected' : ''}>عمومی</option>
                        <option value="basic_training" ${meta.domain === 'basic_training' ? 'selected' : ''}>آموزشی پایه</option>
                        <option value="operational" ${meta.domain === 'operational' ? 'selected' : ''}>عملیاتی</option>
                        <option value="standards" ${meta.domain === 'standards' ? 'selected' : ''}>استانداردها</option>
                        <option value="research" ${meta.domain === 'research' ? 'selected' : ''}>پژوهشی</option>
                        <option value="restricted" ${meta.domain === 'restricted' ? 'selected' : ''}>محرمانه</option>
                        <option value="administrative" ${meta.domain === 'administrative' ? 'selected' : ''}>اداری</option>
                    </select>
                </div>
                <div><label>زیرشاخه (Subcategory):</label><br>
                    <input type="text" id="edit-subcategory-${filename}" value="${escapeHtml(meta.subcategory)}" class="form-control-sm">
                </div>
                <div><label>سطح دسترسی (Audience Access):</label><br>
                    <select id="edit-audience-${filename}" class="form-control-sm">
                        <option value="citizen" ${meta.audience_access === 'citizen' ? 'selected' : ''}>شهروند</option>
                        <option value="expert" ${meta.audience_access === 'expert' ? 'selected' : ''}>متخصص</option>
                        <option value="both" ${meta.audience_access === 'both' ? 'selected' : ''}>هر دو</option>
                        <option value="restricted" ${meta.audience_access === 'restricted' ? 'selected' : ''}>محدود</option>
                    </select>
                </div>
                <div><label>حساسیت (Sensitivity):</label><br>
                    <select id="edit-sensitivity-${filename}" class="form-control-sm">
                        <option value="low" ${meta.sensitivity === 'low' ? 'selected' : ''}>کم</option>
                        <option value="medium" ${meta.sensitivity === 'medium' ? 'selected' : ''}>متوسط</option>
                        <option value="high" ${meta.sensitivity === 'high' ? 'selected' : ''}>بالا</option>
                    </select>
                </div>
                <div><label>سبک پاسخ (Response Style):</label><br>
                    <select id="edit-style-${filename}" class="form-control-sm">
                        <option value="simple" ${meta.response_style === 'simple' ? 'selected' : ''}>ساده</option>
                        <option value="technical" ${meta.response_style === 'technical' ? 'selected' : ''}>فنی</option>
                    </select>
                </div>
                <div><label>اولویت (Priority):</label><br>
                    <select id="edit-priority-${filename}" class="form-control-sm">
                        <option value="normal" ${meta.priority === 'normal' ? 'selected' : ''}>عادی</option>
                        <option value="important" ${meta.priority === 'important' ? 'selected' : ''}>مهم</option>
                        <option value="critical" ${meta.priority === 'critical' ? 'selected' : ''}>بحرانی</option>
                    </select>
                </div>
            </div>
            <div style="margin-bottom: 15px;">
                <button id="save-details-${filename}" class="btn btn-primary btn-sm" data-filename="${filename}" data-folder="${escapeHtml(meta.process_folder)}">ذخیره تغییرات</button>
            </div>
            <hr>
            <h5>🧩 قطعات (چانک‌ها) - ${chunks.length} قطعه</h5>
            <div style="max-height: 300px; overflow-y: auto; border: 1px solid #ddd; border-radius: 5px; padding: 8px; background: white;">
                ${chunks.map((chunk, idx) => `
                    <div style="border-bottom: 1px solid #eee; padding: 8px; margin-bottom: 5px;">
                        <strong>چانک ${idx+1}</strong> (${chunk.metadata?.token_count || 0} توکن)
                        <div style="font-size: 12px; color: #555;">${escapeHtml((chunk.content || '').substring(0, 200))}...</div>
                        ${chunk.metadata?.has_warning ? '<span style="color: red; font-size: 11px;">⚠️ هشدار</span>' : ''}
                    </div>
                `).join('')}
            </div>
        `;
        
        // بستن پنل
        panel.querySelector('.close-panel-btn').onclick = () => panel.remove();
        
        // ذخیره تغییرات
        document.getElementById(`save-details-${filename}`).onclick = async () => {
            const payload = {
                filename: filename,
                process_folder: meta.process_folder,
                domain: document.getElementById(`edit-domain-${filename}`).value,
                subcategory: document.getElementById(`edit-subcategory-${filename}`).value,
                audience_access: document.getElementById(`edit-audience-${filename}`).value,
                sensitivity: document.getElementById(`edit-sensitivity-${filename}`).value,
                response_style: document.getElementById(`edit-style-${filename}`).value,
                priority: document.getElementById(`edit-priority-${filename}`).value
            };
            try {
                const res = await fetch('/api/classification/update', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                if (data.success) {
                    showNotification('تغییرات با موفقیت ذخیره شد', 'success');
                    panel.remove();
                    loadRecentFiles();
                    loadDashboardStats();
                } else {
                    showNotification(data.error || 'خطا در ذخیره', 'error');
                }
            } catch (err) {
                showNotification('خطا در ارتباط با سرور', 'error');
            }
        };
        
    } catch (err) {
        panel.innerHTML = `<div style="color: red;">خطا در بارگذاری اطلاعات: ${err.message}</div>`;
    }
}

// ========== هندلر ویرایش دسته‌بندی (صفحه جداگانه) ==========
function handleEditClassification(e) {
    const filename = e.currentTarget.dataset.filename;
    window.location.href = `/edit-classification?filename=${encodeURIComponent(filename)}`;
}

// ========== هندلرهای قبلی ==========
function handleProcessFile(e) {
    const filename = e.currentTarget.dataset.filename;
    startProcessing(filename);
}
async function handleDeleteFile(e) {
    const filename = e.currentTarget.dataset.filename;
    if (confirm(`آیا از حذف فایل "${filename}" اطمینان دارید؟`)) {
        try {
            await fetch(`/api/file/${encodeURIComponent(filename)}`, { method: 'DELETE' });
            showNotification('فایل با موفقیت حذف شد', 'success');
            loadRecentFiles();
            loadDashboardStats();
        } catch (error) {
            showNotification('خطا در حذف فایل', 'error');
        }
    }
}
function handleCheckboxChange(e) {
    const filename = e.target.dataset.filename;
    if (e.target.checked) selectedFiles.add(filename);
    else selectedFiles.delete(filename);
    updateSelectedCount();
}

// ========== به‌روزرسانی کارت‌های آمار اصلی ==========
function updateStats(files) {
    const total = files.length;
    const processed = files.filter(f => f.status?.status === 'completed').length;
    const active = files.filter(f => f.status?.status === 'processing').length;
    const successRate = total ? Math.round((processed / total) * 100) : 100;
    
    const totalEl = document.getElementById('total-files');
    if (totalEl) totalEl.textContent = total;
    
    const processedEl = document.getElementById('processed-files');
    if (processedEl) processedEl.textContent = processed;
    
    const successEl = document.getElementById('success-rate');
    if (successEl) successEl.textContent = successRate + '٪';
    
    const activeEl = document.getElementById('active-processes');
    if (activeEl) activeEl.textContent = active;
}

function updateSelectedCount() {
    const countEl = document.getElementById('selected-count');
    if (countEl) countEl.textContent = selectedFiles.size;
    
    const processBtn = document.getElementById('process-selected-btn');
    if (processBtn) processBtn.disabled = selectedFiles.size === 0;
    
    const clearBtn = document.getElementById('clear-selected-btn');
    if (clearBtn) clearBtn.disabled = selectedFiles.size === 0;
}

// ========== پردازش فایل ==========
async function startProcessing(filename) {
    showProcessingModal();
    try {
        await fetch(`/api/process/${encodeURIComponent(filename)}`, { method: 'POST' });
        startStatusPolling(filename);
    } catch (error) {
        showNotification('خطا در شروع پردازش', 'error');
        closeProcessingModal();
    }
}
function showProcessingModal() {
    const modal = document.getElementById('processing-modal');
    if (modal) {
        modal.classList.add('show');
        const msgEl = document.getElementById('processing-message');
        if (msgEl) msgEl.textContent = 'در حال پردازش...';
        const progressEl = document.getElementById('processing-progress');
        if (progressEl) progressEl.style.width = '0%';
        const percentEl = document.getElementById('processing-percent');
        if (percentEl) percentEl.textContent = '۰٪';
    }
}
function closeProcessingModal() {
    const modal = document.getElementById('processing-modal');
    if (modal) modal.classList.remove('show');
    stopStatusPolling();
}
function startStatusPolling(filename) {
    stopStatusPolling();
    statusPollingInterval = setInterval(async () => {
        try {
            const res = await fetch(`/api/status/${encodeURIComponent(filename)}`);
            const data = await res.json();
            if (data.success) {
                const progress = document.getElementById('processing-progress');
                if (progress) progress.style.width = data.progress + '%';
                const percent = document.getElementById('processing-percent');
                if (percent) percent.textContent = data.progress + '٪';
                if (data.status === 'completed' || data.status === 'failed') {
                    stopStatusPolling();
                    setTimeout(() => {
                        closeProcessingModal();
                        loadRecentFiles();
                        loadDashboardStats();
                    }, 2000);
                }
            }
        } catch (e) { console.error(e); }
    }, 1000);
}
function stopStatusPolling() {
    clearInterval(statusPollingInterval);
    statusPollingInterval = null;
}

// ========== مشاهده گزارش پردازش ==========
async function handleViewReport(e) {
    const filename = e.currentTarget.dataset.filename;
    await showProcessingReport(filename);
}
async function showProcessingReport(filename) {
    try {
        showLoading();
        const response = await fetch(`/api/results/${encodeURIComponent(filename)}`);
        const data = await response.json();
        if (!data.success) {
            showNotification(data.error || 'گزارش یافت نشد', 'error');
            return;
        }
        const results = data.results;
        const classification = results.classification || {};
        const docType = classification.document_type || 'operational';
        const priority = classification.priority_level || 'normal';
        const chunks = results.final_chunks || [];
        const reportContent = document.getElementById('report-content');
        if (!reportContent) return;
        reportContent.innerHTML = `
            <div class="report-summary">
                <div class="report-header">
                    <span class="badge badge-${docType}">${getDocTypeText(docType)}</span>
                    <span class="priority-badge priority-${priority}">${getPriorityText(priority)}</span>
                </div>
                <div class="report-stats">
                    <div><i class="fas fa-cubes"></i> تعداد چانک‌ها: ${chunks.length}</div>
                    <div><i class="fas fa-table"></i> تعداد جداول: ${results.preprocessing?.tables_count || 0}</div>
                </div>
            </div>
            <div class="report-chunks">
                <h4>🧩 چانک‌های تولید شده</h4>
                <div class="chunks-list">
                    ${chunks.map((chunk, idx) => `
                        <div class="chunk-item">
                            <div class="chunk-header">
                                <span class="chunk-number">چانک ${idx + 1}</span>
                                <span class="chunk-tokens">~${chunk.metadata?.token_count || 0} توکن</span>
                                ${chunk.metadata?.has_warning ? '<span class="priority-critical" style="padding:2px 8px; border-radius:50px; font-size:11px;"><i class="fas fa-exclamation-triangle"></i> هشدار</span>' : ''}
                            </div>
                            <div class="chunk-content">${(chunk.content || '').substring(0, 200)}...</div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
        const modal = document.getElementById('report-modal');
        if (modal) modal.classList.add('show');
    } catch (error) {
        console.error('خطا در دریافت گزارش:', error);
        showNotification('خطا در دریافت گزارش', 'error');
    } finally {
        hideLoading();
    }
}

// ========== آپلود فایل ==========
function setupDragDrop() {
    const area = document.getElementById('upload-area');
    const input = document.getElementById('file-input');
    if (!area || !input) return;
    area.onclick = () => input.click();
    input.onchange = (e) => handleFiles(e.target.files);
    area.ondragover = (e) => { e.preventDefault(); area.classList.add('dragover'); };
    area.ondragleave = () => area.classList.remove('dragover');
    area.ondrop = (e) => { e.preventDefault(); area.classList.remove('dragover'); handleFiles(e.dataTransfer.files); };
}
async function handleFiles(files) {
    if (!files || !files.length) return;
    const valid = Array.from(files).filter(f => {
        const ext = f.name.slice(f.name.lastIndexOf('.')).toLowerCase();
        return ['.pdf', '.docx', '.doc', '.txt', '.json'].includes(ext) && f.size <= 100 * 1024 * 1024;
    });
    if (!valid.length) { showNotification('فایل معتبر یافت نشد', 'warning'); return; }
    showLoading();
    let success = 0;
    for (const f of valid) {
        const fd = new FormData(); fd.append('file', f);
        try {
            const res = await fetch('/api/upload', { method: 'POST', body: fd });
            const data = await res.json();
            if (data.success) success++;
        } catch (e) { console.error(e); }
    }
    hideLoading();
    if (success) {
        showNotification(`${success} فایل با موفقیت آپلود شد`, 'success');
        loadRecentFiles();
        loadDashboardStats();
    }
}

// ========== جستجو ==========
function setupSearch() {
    const btn = document.getElementById('search-btn');
    const input = document.getElementById('quick-search');
    if (btn && input) {
        btn.onclick = performRagSearch;
        input.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') performRagSearch();
        });
    }
}

// ========== مدیریت مودال‌ها ==========
function setupModals() {
    document.querySelectorAll('.close-modal').forEach(btn => {
        btn.onclick = (e) => { const modal = e.target.closest('.modal'); if (modal) modal.classList.remove('show'); };
    });
    document.querySelectorAll('.modal').forEach(modal => {
        modal.onclick = (e) => { if (e.target === modal) modal.classList.remove('show'); };
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') document.querySelectorAll('.modal.show').forEach(m => m.classList.remove('show'));
    });
}

// ========== تاریخ و زمان ==========
function updateDateTime() {
    const el = document.getElementById('current-time');
    if (el) {
        el.textContent = new Date().toLocaleDateString('fa-IR', {
            year: 'numeric', month: 'long', day: 'numeric',
            hour: '2-digit', minute: '2-digit', second: '2-digit'
        });
    }
}

// ========== بروزرسانی خودکار ==========
function startAutoRefresh() {
    setInterval(loadRecentFiles, 60000);
}

// ========== بارگذاری آمار داشبورد (هماهنگ با دامنه‌های جدید) ==========
async function loadDashboardStats() {
    try {
        const response = await fetch('/api/dashboard/stats');
        const data = await response.json();
        if (!data.success) {
            console.error('خطا در دریافت آمار داشبورد:', data.error);
            return;
        }
        const s = data.stats;

        // وضعیت اسناد
        const totalEl = document.getElementById('stats-total-files');
        if (totalEl) totalEl.textContent = s.files.total;
        
        const processedEl = document.getElementById('stats-processed-files');
        if (processedEl) processedEl.textContent = s.files.processed;
        
        const pendingEl = document.getElementById('stats-pending-files');
        if (pendingEl) pendingEl.textContent = (s.files.pending || 0) + (s.files.processing || 0);
        
        const failedEl = document.getElementById('stats-failed-files');
        if (failedEl) failedEl.textContent = s.files.failed || 0;

        // کیفیت پیش‌پردازش
        const quality = s.files.success_rate || 0;
        const qualityEl = document.getElementById('stats-quality-score');
        if (qualityEl) qualityEl.textContent = quality + '٪';
        
        const qualityProgress = document.getElementById('stats-quality-progress');
        if (qualityProgress) qualityProgress.style.width = quality + '%';

        // زبان‌ها
        if (s.language) {
            const persian = Math.round((s.language.persian_ratio || 0) * 100);
            const english = Math.round((s.language.english_ratio || 0) * 100);
            const mixed = Math.round((s.language.mixed_ratio || 0) * 100);
            
            const faEl = document.getElementById('stats-lang-fa');
            if (faEl) faEl.textContent = persian + '٪';
            
            const enEl = document.getElementById('stats-lang-en');
            if (enEl) enEl.textContent = english + '٪';
            
            const mixedEl = document.getElementById('stats-lang-mixed');
            if (mixedEl) mixedEl.textContent = mixed + '٪';
        } else {
            const faEl = document.getElementById('stats-lang-fa');
            if (faEl) faEl.textContent = '۰٪';
            const enEl = document.getElementById('stats-lang-en');
            if (enEl) enEl.textContent = '۰٪';
            const mixedEl = document.getElementById('stats-lang-mixed');
            if (mixedEl) mixedEl.textContent = '۰٪';
        }

        // طبقه‌بندی سند (۷ دامنه جدید)
        const docTypes = ['public', 'basic_training', 'operational', 'standards', 'research', 'restricted', 'administrative'];
        for (const dt of docTypes) {
            const el = document.getElementById(`stat-doc-${dt}`);
            if (el) el.textContent = s.documents?.[dt] || 0;
        }

        // چانک‌ها
        const chunksTotalEl = document.getElementById('stats-chunks-total');
        if (chunksTotalEl) chunksTotalEl.textContent = s.chunks?.total || 0;
        
        const chunksAvgEl = document.getElementById('stats-chunks-avg');
        if (chunksAvgEl) chunksAvgEl.textContent = s.chunks?.avg_tokens || 0;
        
        const chunksIssuesEl = document.getElementById('stats-chunks-issues');
        if (chunksIssuesEl) chunksIssuesEl.textContent = s.chunks?.without_metadata || 0;

        // ===== هشدارها (عددها در دکمه‌های مخصوص قرار می‌گیرند) =====
        const alertMetaEl = document.getElementById('stats-alert-no-metadata');
        if (alertMetaEl) alertMetaEl.textContent = s.alerts?.high_priority_no_metadata || 0;
        
        const alertSopEl = document.getElementById('stats-alert-outdated-sops');
        if (alertSopEl) alertSopEl.textContent = s.alerts?.outdated_sops || 0;
        
        const alertChunkEl = document.getElementById('stats-alert-no-chunking');
        if (alertChunkEl) alertChunkEl.textContent = s.alerts?.new_docs_without_chunking || 0;

        // خطاهای Pipeline
        const preEl = document.getElementById('stats-error-preprocessor');
        if (preEl) preEl.textContent = s.errors?.preprocessor || 0;
        
        const classEl = document.getElementById('stats-error-classifier');
        if (classEl) classEl.textContent = s.errors?.classifier || 0;
        
        const chunkErrEl = document.getElementById('stats-error-chunker');
        if (chunkErrEl) chunkErrEl.textContent = s.errors?.chunker || 0;
        
        const enhEl = document.getElementById('stats-error-enhancement');
        if (enhEl) enhEl.textContent = s.errors?.enhancement || 0;

        // ریسک و امنیت
        const riskSensitiveEl = document.getElementById('stats-risk-sensitive');
        if (riskSensitiveEl) riskSensitiveEl.textContent = s.documents?.critical_priority || 0;
        
        const riskReviewEl = document.getElementById('stats-risk-review');
        if (riskReviewEl) riskReviewEl.textContent = s.chunks?.with_warning || 0;
        
        const riskCitationEl = document.getElementById('stats-risk-citation');
        if (riskCitationEl) riskCitationEl.textContent = s.chunks?.without_metadata || 0;

        // آخرین تغییرات
        const lastUpdateEl = document.getElementById('stats-last-update');
        if (lastUpdateEl && s.last_update) lastUpdateEl.textContent = s.last_update;
        
        const userEl = document.getElementById('stats-last-user');
        if (userEl) userEl.textContent = 'سیستم';
        
        const sopEl = document.getElementById('stats-sop-version');
        if (sopEl) sopEl.textContent = 'v2.3.1';

        // فضای ذخیره‌سازی
        try {
            if (s.storage?.raw) {
                const rawUsed = document.getElementById('storage-raw-used');
                if (rawUsed) {
                    if (s.storage.raw.used_mb) {
                        rawUsed.textContent = s.storage.raw.used_mb.toFixed(2) + ' مگابایت';
                    } else {
                        const mb = (s.storage.raw.used_gb || 0) * 1024;
                        rawUsed.textContent = mb.toFixed(2) + ' مگابایت';
                    }
                }
                const rawTotal = document.getElementById('storage-raw-total');
                if (rawTotal) rawTotal.textContent = s.storage.raw.total_gb || 10;
                const rawProgress = document.getElementById('storage-raw-progress');
                if (rawProgress) rawProgress.style.width = (s.storage.raw.percent || 0) + '%';
                const rawPercent = document.getElementById('storage-raw-percent');
                if (rawPercent) rawPercent.textContent = (s.storage.raw.percent || 0).toFixed(2);
            }
        } catch (e) { console.error(e); }

        try {
            if (s.storage?.processed) {
                const procUsed = document.getElementById('storage-processed-used');
                if (procUsed) {
                    if (s.storage.processed.used_mb) {
                        procUsed.textContent = s.storage.processed.used_mb.toFixed(2) + ' مگابایت';
                    } else {
                        const mb = (s.storage.processed.used_gb || 0) * 1024;
                        procUsed.textContent = mb.toFixed(2) + ' مگابایت';
                    }
                }
                const procTotal = document.getElementById('storage-processed-total');
                if (procTotal) procTotal.textContent = s.storage.processed.total_gb || 5;
                const procProgress = document.getElementById('storage-processed-progress');
                if (procProgress) procProgress.style.width = (s.storage.processed.percent || 0) + '%';
                const procPercent = document.getElementById('storage-processed-percent');
                if (procPercent) procPercent.textContent = (s.storage.processed.percent || 0).toFixed(2);
            }
        } catch (e) { console.error(e); }

    } catch (error) {
        console.error('خطا در دریافت آمار داشبورد:', error);
    }
}

// ========== انتخاب همه / لغو انتخاب ==========
function selectAllFiles() {
    document.querySelectorAll('.file-checkbox').forEach(cb => { 
        cb.checked = true; 
        selectedFiles.add(cb.dataset.filename); 
    });
    updateSelectedCount();
}
function deselectAllFiles() {
    document.querySelectorAll('.file-checkbox').forEach(cb => { 
        cb.checked = false; 
        selectedFiles.clear(); 
    });
    updateSelectedCount();
}

// ========== تابع escapeHtml برای امنیت ==========
function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/[&<>]/g, function(m) {
        if (m === '&') return '&amp;';
        if (m === '<') return '&lt;';
        if (m === '>') return '&gt;';
        return m;
    });
}

// ========== توابع فیلتر هشدارها (جدید) ==========
function filterFilesByAlert(filterType) {
    if (!allFiles.length) return;
    let filtered = [];
    if (filterType === 'critical_no_metadata') {
        // فایل‌هایی که وضعیت completed دارند و اولویت بحرانی هستند ولی متادیتای دسته‌بندی ناقص است
        // برای نمونه فعلاً فایل‌های completed را نشان می‌دهیم – در آینده با اطلاعات بیشتر بهبود می‌یابد
        filtered = allFiles.filter(f => f.status?.status === 'completed');
        // TODO: در backend اطلاعات priority و document_type را به allFiles اضافه کنید
    } else if (filterType === 'pending_files') {
        filtered = allFiles.filter(f => f.status?.status === 'pending' || f.status?.status === 'processing');
    } else if (filterType === 'outdated_sop') {
        // هشدار SOP – در حال حاضر غیرفعال
        filtered = [];
    }
    if (filtered.length === 0) {
        showNotification('هیچ فایلی با این معیار یافت نشد', 'info', 3000);
        return;
    }
    renderFilesList(filtered);
    showResetButton();
}

function showResetButton() {
    let resetBtn = document.getElementById('reset-filter-btn');
    if (resetBtn) resetBtn.remove();
    resetBtn = document.createElement('button');
    resetBtn.id = 'reset-filter-btn';
    resetBtn.innerText = 'نمایش همه فایل‌ها';
    resetBtn.className = 'btn btn-sm btn-secondary';
    resetBtn.style.margin = '10px 0';
    resetBtn.onclick = () => {
        loadRecentFiles();
        resetBtn.remove();
        activeFilter = null;
    };
    const filesContainer = document.getElementById('files-list');
    if (filesContainer && filesContainer.parentNode) {
        filesContainer.parentNode.insertBefore(resetBtn, filesContainer);
    }
}

function attachAlertFilters() {
    // المان‌های عدد هشدار (که اکنون باید دکمه باشند)
    const criticalBtn = document.getElementById('stats-alert-no-metadata');
    const pendingBtn = document.getElementById('stats-alert-no-chunking');
    const sopBtn = document.getElementById('stats-alert-outdated-sops');
    
    if (criticalBtn) {
        criticalBtn.removeEventListener('click', handleCriticalClick);
        criticalBtn.addEventListener('click', () => filterFilesByAlert('critical_no_metadata'));
        // تغییر ظاهر به دکمه (اگر هنوز span است، این کار انجام نشود – بهتر است در HTML تغییر دهید)
        if (criticalBtn.tagName !== 'BUTTON') {
            criticalBtn.style.cursor = 'pointer';
            criticalBtn.style.textDecoration = 'underline';
        }
    }
    if (pendingBtn) {
        pendingBtn.removeEventListener('click', handlePendingClick);
        pendingBtn.addEventListener('click', () => filterFilesByAlert('pending_files'));
        if (pendingBtn.tagName !== 'BUTTON') {
            pendingBtn.style.cursor = 'pointer';
            pendingBtn.style.textDecoration = 'underline';
        }
    }
    if (sopBtn) {
        sopBtn.removeEventListener('click', handleSopClick);
        sopBtn.addEventListener('click', () => filterFilesByAlert('outdated_sop'));
        if (sopBtn.tagName !== 'BUTTON') {
            sopBtn.style.cursor = 'pointer';
            sopBtn.style.textDecoration = 'underline';
        }
    }
}

// رویدادهای کمکی برای removeEventListener
function handleCriticalClick() {}
function handlePendingClick() {}
function handleSopClick() {}

// ========== مقداردهی اولیه ==========
async function init() {
    await loadRecentFiles();
    await loadDashboardStats();

    setupDragDrop();
    setupSearch();
    setupModals();
    attachAlertFilters(); // ===== اضافه شده =====

    startAutoRefresh();
    setInterval(loadDashboardStats, 30000);
    updateDateTime();
    setInterval(updateDateTime, 1000);

    const processBtn = document.getElementById('process-selected-btn');
    if (processBtn) {
        processBtn.addEventListener('click', async () => {
            if (selectedFiles.size) {
                for (const f of selectedFiles) {
                    await fetch(`/api/process/${encodeURIComponent(f)}`, { method: 'POST' });
                }
                showNotification(`${selectedFiles.size} فایل به صف پردازش اضافه شد`, 'success');
                loadRecentFiles();
                loadDashboardStats();
            }
        });
    }

    const clearBtn = document.getElementById('clear-selected-btn');
    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            selectedFiles.clear();
            document.querySelectorAll('.file-checkbox').forEach(cb => cb.checked = false);
            updateSelectedCount();
        });
    }

    const selectAllBtn = document.getElementById('select-all-btn');
    if (selectAllBtn) selectAllBtn.addEventListener('click', selectAllFiles);
    
    const deselectAllBtn = document.getElementById('deselect-all-btn');
    if (deselectAllBtn) deselectAllBtn.addEventListener('click', deselectAllFiles);
    
    const refreshBtn = document.getElementById('refresh-files-btn');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', () => {
            loadRecentFiles();
            showNotification('لیست فایل‌ها بروزرسانی شد', 'info', 2000);
        });
    }
}

// ========== انیمیشن چرخش ==========
(() => {
    const style = document.createElement('style');
    style.textContent = '@keyframes spin { 0% { transform: rotate(0); } 100% { transform: rotate(360deg); } }';
    document.head.appendChild(style);
})();

// ==================================================
// توابع جستجوی معنایی با RAG
// ==================================================
async function performRagSearch() {
    const query = document.getElementById('quick-search').value.trim();
    if (!query) {
        showNotification('لطفاً عبارت جستجو را وارد کنید', 'warning');
        return;
    }

    const docType = document.getElementById('doc-type-filter').value;
    const priority = document.getElementById('priority-filter').value;
    
    let filters = {};
    if (docType !== 'all') filters.document_type = docType;
    if (priority !== 'all') filters.priority = priority;

    showLoading();
    try {
        const response = await fetch('/api/rag/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                top_k: 10,
                use_reranker: true,
                filters: filters
            })
        });
        const data = await response.json();
        if (!data.success) {
            showNotification(data.error || 'خطا در جستجو', 'error');
            return;
        }
        displayRagResults(data.results, query);
    } catch (error) {
        console.error('خطا در جستجو:', error);
        showNotification('خطا در ارتباط با سرور', 'error');
    } finally {
        hideLoading();
    }
}

function displayRagResults(results, query) {
    const modal = document.getElementById('rag-search-modal');
    const container = document.getElementById('rag-search-results');
    if (!modal || !container) return;

    if (!results || results.length === 0) {
        container.innerHTML = `<div class="empty-message"><i class="fas fa-search"></i><p>نتیجه‌ای برای "${query}" یافت نشد</p></div>`;
    } else {
        let html = `<p class="search-stats">${results.length} نتیجه برای <strong>${query}</strong></p>`;
        results.forEach((r, idx) => {
            const score = (r.score * 100).toFixed(1);
            const tableClass = r.metadata?.has_table ? 'result-table-content' : '';
            html += `
                <div class="search-result-item">
                    <div class="result-header">
                        <span class="result-number">${idx + 1}</span>
                        <span class="result-score" style="background: ${getScoreColor(r.score)}">${score}٪</span>
                        <span class="result-type badge badge-${r.metadata?.document_type || 'unknown'}">${getDocTypeText(r.metadata?.document_type)}</span>
                        <span class="priority-badge priority-${r.metadata?.priority || 'normal'}">${getPriorityText(r.metadata?.priority)}</span>
                    </div>
                    <div class="result-content ${tableClass}">${r.text}</div>
                    <div class="result-meta">
                        <span><i class="fas fa-file"></i> ${r.metadata?.source || 'نامشخص'}</span>
                        ${r.metadata?.has_warning ? '<span class="warning-badge"><i class="fas fa-exclamation-triangle"></i> هشدار</span>' : ''}
                        ${r.metadata?.has_table ? '<span class="table-badge"><i class="fas fa-table"></i> جدول</span>' : ''}
                    </div>
                </div>
            `;
        });
        container.innerHTML = html;
    }
    modal.classList.add('show');
}

function getScoreColor(score) {
    if (score > 0.7) return '#4CAF50';
    if (score > 0.4) return '#FFC107';
    return '#F44336';
}

// ========== راه‌اندازی نهایی ==========
document.addEventListener('DOMContentLoaded', init);