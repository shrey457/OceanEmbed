// OceanEmbed Scientific Workbench Controller
const daySlider = document.getElementById('day-slider');
const dayVal = document.getElementById('day-val');
const dateDisplay = document.getElementById('date-display');
const dateText = document.getElementById('date-text');
const datePicker = document.getElementById('date-picker');
const calendarBtn = document.getElementById('calendar-btn');
const headerDate = document.getElementById('header-date');
const splitBadge = document.getElementById('split-badge');
const depthSlider = document.getElementById('depth-slider');
const depthVal = document.getElementById('depth-val');
const depthGrid = document.getElementById('depth-grid');
const loadBtn = document.getElementById('load-btn');
const exportBtn = document.getElementById('export-btn');
const loadingBar = document.getElementById('loading');
const probeLabel = document.getElementById('probe-label');
const resetProbeBtn = document.getElementById('reset-probe-btn');

// Metric elements
const mAcc = document.getElementById('m-acc');
const mDayAcc = document.getElementById('m-day-acc');
const mRmse = document.getElementById('m-rmse');
const mMae = document.getElementById('m-mae');
const mBias = document.getElementById('m-bias');
const mCorr = document.getElementById('m-corr');
const mTrue = document.getElementById('true-mean');
const mPred = document.getElementById('pred-mean');

let globalConfig = null;
let currentData = null;
let loadedDayIdx = 0;
let dayColumnAcc = null;
let probedPoint = null; // { latIdx, lonIdx, lat, lon }
let clickListenersBound = false;

function makeMapLayout() {
    return {
        paper_bgcolor: '#11161d',
        plot_bgcolor: '#0b0f14',
        margin: { t: 10, r: 58, b: 38, l: 48 },
        font: { family: 'Inter, sans-serif', size: 11, color: '#8b949e' },
        xaxis: {
            title: { text: 'Longitude (deg E)', standoff: 6 },
            gridcolor: '#1e2631',
            linecolor: '#2d3748',
            zeroline: false,
            tickfont: { family: 'JetBrains Mono, monospace', size: 10 }
        },
        yaxis: {
            title: { text: 'Latitude (deg N)', standoff: 6 },
            gridcolor: '#1e2631',
            linecolor: '#2d3748',
            zeroline: false,
            tickfont: { family: 'JetBrains Mono, monospace', size: 10 }
        }
    };
}

function dayIndexToUTCDate(dayIdx) {
    const base = new Date(Date.UTC(2023, 0, 1));
    base.setUTCDate(base.getUTCDate() + dayIdx);
    return base;
}

function dayIndexToISODate(dayIdx) {
    return dayIndexToUTCDate(dayIdx).toISOString().slice(0, 10);
}

function dayIndexToIndianNumeric(dayIdx) {
    return dayIndexToUTCDate(dayIdx).toLocaleDateString('en-IN', {
        timeZone: 'UTC',
        day: '2-digit',
        month: '2-digit',
        year: 'numeric'
    });
}

function dayIndexToIndianLong(dayIdx) {
    return dayIndexToUTCDate(dayIdx).toLocaleDateString('en-IN', {
        timeZone: 'UTC',
        day: '2-digit',
        month: 'short',
        year: 'numeric'
    });
}

function isoDateToDayIndex(isoStr) {
    if (!isoStr) return 0;
    const [y, m, d] = isoStr.split('-').map(Number);
    const target = Date.UTC(y, m - 1, d);
    const start = Date.UTC(2023, 0, 1);
    const diff = Math.round((target - start) / 86400000);
    const maxIdx = globalConfig ? globalConfig.num_days - 1 : 364;
    return Math.max(0, Math.min(maxIdx, diff));
}

function isTestSplit(dayIdx) {
    if (!globalConfig) return false;
    const testSize = Math.max(1, Math.floor(0.2 * globalConfig.num_days));
    return dayIdx >= (globalConfig.num_days - testSize);
}

function ddmmyyyyToDayIndex(str) {
    const match = /^(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{4})$/.exec((str || '').trim());
    if (!match) return null;
    const d = Number(match[1]);
    const m = Number(match[2]);
    const y = Number(match[3]);
    const target = Date.UTC(y, m - 1, d);
    const check = new Date(target);
    if (check.getUTCFullYear() !== y || check.getUTCMonth() !== m - 1 || check.getUTCDate() !== d) return null;
    const diff = Math.round((target - Date.UTC(2023, 0, 1)) / 86400000);
    const maxIdx = globalConfig ? globalConfig.num_days - 1 : 364;
    return Math.max(0, Math.min(maxIdx, diff));
}

function updateTemporalUI(dayIdx) {
    const isoStr = dayIndexToISODate(dayIdx);
    const inNumeric = dayIndexToIndianNumeric(dayIdx);
    const inLong = dayIndexToIndianLong(dayIdx);
    const total = globalConfig ? globalConfig.num_days : '--';
    dayVal.textContent = `Day ${dayIdx + 1} / ${total}`;
    dateDisplay.textContent = inLong;
    headerDate.textContent = inNumeric;
    dateText.value = inNumeric;
    datePicker.value = isoStr;

    const inTest = isTestSplit(dayIdx);
    splitBadge.textContent = inTest ? 'UNSEEN TEST' : 'TRAIN SPLIT';
    splitBadge.className = `badge ${inTest ? 'test' : 'train'}`;
}

function buildDepthButtons(depths) {
    depthGrid.innerHTML = '';
    depths.forEach((depth, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'depth-btn';
        btn.textContent = `${depth}m`;
        btn.dataset.depthIdx = idx;
        btn.disabled = true;
        btn.addEventListener('click', () => {
            depthSlider.value = idx;
            renderDepth(idx);
        });
        depthGrid.appendChild(btn);
    });
}

function setActiveDepthButton(depthIdx) {
    const buttons = depthGrid.querySelectorAll('.depth-btn');
    buttons.forEach((btn) => {
        btn.disabled = false;
        btn.classList.toggle('active', parseInt(btn.dataset.depthIdx, 10) === depthIdx);
    });
}

async function fetchConfig() {
    const res = await fetch('/api/config');
    globalConfig = await res.json();

    const maxIdx = Math.max(0, globalConfig.num_days - 1);
    daySlider.max = maxIdx;
    datePicker.min = dayIndexToISODate(0);
    datePicker.max = dayIndexToISODate(maxIdx);
    depthSlider.max = Math.max(0, globalConfig.depths.length - 1);
    buildDepthButtons(globalConfig.depths);
    updateTemporalUI(0);
}

function rmseToAccuracyPct(rmse) {
    return Math.max(0, Math.min(100, (1 - rmse / 30.0) * 100));
}

function computeDayColumnAccuracy(data) {
    let sumSq = 0;
    let count = 0;
    for (let d = 0; d < data.true.length; d++) {
        const tSlice = data.true[d];
        const pSlice = data.pred[d];
        for (let r = 0; r < tSlice.length; r++) {
            for (let c = 0; c < tSlice[r].length; c++) {
                const tVal = tSlice[r][c];
                const pVal = pSlice[r][c];
                if (tVal !== null && pVal !== null) {
                    const diff = pVal - tVal;
                    sumSq += diff * diff;
                    count++;
                }
            }
        }
    }
    if (count === 0) return 0;
    return rmseToAccuracyPct(Math.sqrt(sumSq / count));
}

async function loadDayData(dayIdx) {
    const idx = parseInt(dayIdx, 10);
    loadingBar.classList.add('active');
    loadBtn.disabled = true;
    try {
        const res = await fetch(`/api/predict/${idx}`);
        currentData = await res.json();
        loadedDayIdx = idx;
        dayColumnAcc = computeDayColumnAccuracy(currentData);
        depthSlider.disabled = false;
        exportBtn.disabled = false;
        updateTemporalUI(idx);
        renderDepth(parseInt(depthSlider.value, 10));
    } catch (err) {
        console.error('Failed to load prediction:', err);
    } finally {
        loadingBar.classList.remove('active');
        loadBtn.disabled = false;
    }
}

function computeSliceStats(true2D, pred2D) {
    const rows = true2D.length;
    const cols = true2D[0].length;
    const err2D = new Array(rows);

    let count = 0;
    let sumTrue = 0;
    let sumPred = 0;
    let sumErr = 0;
    let sumAbsErr = 0;
    let sumSqErr = 0;
    let tMin = Infinity;
    let tMax = -Infinity;
    let errAbsMax = 0;

    for (let r = 0; r < rows; r++) {
        const errRow = new Array(cols);
        for (let c = 0; c < cols; c++) {
            const tVal = true2D[r][c];
            const pVal = pred2D[r][c];
            if (tVal !== null && pVal !== null) {
                const err = pVal - tVal;
                errRow[c] = err;
                sumTrue += tVal;
                sumPred += pVal;
                sumErr += err;
                sumAbsErr += Math.abs(err);
                sumSqErr += err * err;
                if (tVal < tMin) tMin = tVal;
                if (pVal < tMin) tMin = pVal;
                if (tVal > tMax) tMax = tVal;
                if (pVal > tMax) tMax = pVal;
                if (Math.abs(err) > errAbsMax) errAbsMax = Math.abs(err);
                count++;
            } else {
                errRow[c] = null;
            }
        }
        err2D[r] = errRow;
    }

    if (count === 0) {
        return {
            err2D, trueMean: 0, predMean: 0, mae: 0, rmse: 0, bias: 0, corr: 0,
            tMin: 0, tMax: 30, errLimit: 2
        };
    }

    const trueMean = sumTrue / count;
    const predMean = sumPred / count;

    // Second pass for Pearson r across valid ocean cells
    let cov = 0;
    let varT = 0;
    let varP = 0;
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const tVal = true2D[r][c];
            const pVal = pred2D[r][c];
            if (tVal !== null && pVal !== null) {
                const dt = tVal - trueMean;
                const dp = pVal - predMean;
                cov += dt * dp;
                varT += dt * dt;
                varP += dp * dp;
            }
        }
    }

    const corr = (varT > 0 && varP > 0) ? cov / Math.sqrt(varT * varP) : 0;
    if (tMax - tMin < 0.5) {
        tMin -= 0.25;
        tMax += 0.25;
    }
    const errLimit = Math.min(3.0, Math.max(0.75, Math.ceil(errAbsMax * 2) / 2));

    return {
        err2D,
        trueMean,
        predMean,
        mae: sumAbsErr / count,
        rmse: Math.sqrt(sumSqErr / count),
        bias: sumErr / count,
        corr,
        tMin,
        tMax,
        errLimit
    };
}

function buildProbeTrace() {
    if (!probedPoint) return [];
    return [{
        x: [probedPoint.lon],
        y: [probedPoint.lat],
        mode: 'markers',
        type: 'scatter',
        marker: {
            symbol: 'cross-thin',
            size: 12,
            color: '#ffffff',
            line: { width: 2, color: '#ffffff' }
        },
        hoverinfo: 'skip',
        showlegend: false
    }];
}

function renderProfileChart(currentDepthIdx) {
    if (!currentData || !globalConfig) return;

    const depths = globalConfig.depths;
    const trueProfile = [];
    const predProfile = [];

    if (probedPoint) {
        const { latIdx, lonIdx, lat, lon } = probedPoint;
        for (let d = 0; d < depths.length; d++) {
            trueProfile.push(currentData.true[d][latIdx][lonIdx]);
            predProfile.push(currentData.pred[d][latIdx][lonIdx]);
        }
        probeLabel.textContent = `${lat.toFixed(2)}N, ${lon.toFixed(2)}E`;
        resetProbeBtn.hidden = false;
    } else {
        for (let d = 0; d < depths.length; d++) {
            const tSlice = currentData.true[d];
            const pSlice = currentData.pred[d];
            let sumT = 0, sumP = 0, n = 0;
            for (let r = 0; r < tSlice.length; r++) {
                for (let c = 0; c < tSlice[r].length; c++) {
                    if (tSlice[r][c] !== null && pSlice[r][c] !== null) {
                        sumT += tSlice[r][c];
                        sumP += pSlice[r][c];
                        n++;
                    }
                }
            }
            trueProfile.push(n > 0 ? sumT / n : null);
            predProfile.push(n > 0 ? sumP / n : null);
        }
        probeLabel.textContent = 'Basin Mean (Click map to probe)';
        resetProbeBtn.hidden = true;
    }

    const traces = [
        {
            x: trueProfile,
            y: depths,
            name: 'GLORYS True',
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#e6edf3', width: 2 },
            marker: { size: 5 }
        },
        {
            x: predProfile,
            y: depths,
            name: 'OceanEmbed AI',
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#2f81f7', width: 2, dash: 'dot' },
            marker: { size: 5 }
        }
    ];

    const activeDepth = depths[currentDepthIdx];
    const profileLayout = {
        paper_bgcolor: '#11161d',
        plot_bgcolor: '#0b0f14',
        margin: { t: 14, r: 20, b: 40, l: 56 },
        font: { family: 'Inter, sans-serif', size: 11, color: '#8b949e' },
        legend: {
            x: 0.98, y: 0.04, xanchor: 'right', yanchor: 'bottom',
            bgcolor: 'rgba(17, 22, 29, 0.85)',
            bordercolor: '#1e2631',
            borderwidth: 1
        },
        xaxis: {
            title: { text: 'Temperature (deg C)', standoff: 6 },
            gridcolor: '#1e2631',
            linecolor: '#2d3748',
            zeroline: false,
            tickfont: { family: 'JetBrains Mono, monospace', size: 10 }
        },
        yaxis: {
            title: { text: 'Depth (m)', standoff: 6 },
            autorange: 'reversed',
            gridcolor: '#1e2631',
            linecolor: '#2d3748',
            zeroline: false,
            tickfont: { family: 'JetBrains Mono, monospace', size: 10 }
        },
        shapes: [{
            type: 'line',
            xref: 'paper',
            x0: 0, x1: 1,
            y0: activeDepth, y1: activeDepth,
            line: { color: '#6e7681', width: 1, dash: 'dash' }
        }]
    };

    Plotly.react('profile-chart', traces, profileLayout, { responsive: true, displayModeBar: false });
}

function bindMapClickHandlers() {
    if (clickListenersBound) return;
    clickListenersBound = true;

    ['true-map', 'pred-map', 'error-map'].forEach((id) => {
        const el = document.getElementById(id);
        el.on('plotly_click', (evt) => {
            if (!evt || !evt.points || !evt.points.length || !currentData) return;
            const pt = evt.points[0];
            const lonIdx = globalConfig.lons.indexOf(pt.x);
            const latIdx = globalConfig.lats.indexOf(pt.y);
            if (lonIdx < 0 || latIdx < 0) return;

            const depthIdx = parseInt(depthSlider.value, 10);
            if (currentData.true[depthIdx][latIdx][lonIdx] === null) return;

            probedPoint = { latIdx, lonIdx, lat: pt.y, lon: pt.x };
            renderDepth(depthIdx);
        });
    });
}

function renderDepth(depthIdx) {
    if (!currentData || !globalConfig) return;
    const dIdx = parseInt(depthIdx, 10);

    const trueSlice = currentData.true[dIdx];
    const predSlice = currentData.pred[dIdx];
    const stats = computeSliceStats(trueSlice, predSlice);

    mAcc.textContent = `${rmseToAccuracyPct(stats.rmse).toFixed(2)}%`;
    mDayAcc.textContent = dayColumnAcc !== null ? `${dayColumnAcc.toFixed(2)}%` : '--';
    mRmse.textContent = `${stats.rmse.toFixed(4)} C`;
    mMae.textContent = `${stats.mae.toFixed(4)} C`;
    mBias.textContent = `${stats.bias >= 0 ? '+' : ''}${stats.bias.toFixed(4)} C`;
    mCorr.textContent = stats.corr.toFixed(4);
    mTrue.textContent = `${stats.trueMean.toFixed(3)} C`;
    mPred.textContent = `${stats.predMean.toFixed(3)} C`;

    depthVal.textContent = `${globalConfig.depths[dIdx]} m`;
    setActiveDepthButton(dIdx);

    const colorbarCommon = {
        thickness: 12,
        len: 0.9,
        tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#8b949e' },
        title: { text: 'C', side: 'top', font: { size: 10, color: '#8b949e' } }
    };

    const traceTrue = {
        z: trueSlice,
        x: globalConfig.lons,
        y: globalConfig.lats,
        type: 'heatmap',
        colorscale: 'RdYlBu',
        reversescale: true,
        zmin: stats.tMin,
        zmax: stats.tMax,
        hoverongaps: false,
        hovertemplate: 'Lat %{y:.2f}N, Lon %{x:.2f}E<br>True: %{z:.2f} C<extra></extra>',
        colorbar: colorbarCommon
    };

    const tracePred = {
        z: predSlice,
        x: globalConfig.lons,
        y: globalConfig.lats,
        type: 'heatmap',
        colorscale: 'RdYlBu',
        reversescale: true,
        zmin: stats.tMin,
        zmax: stats.tMax,
        hoverongaps: false,
        hovertemplate: 'Lat %{y:.2f}N, Lon %{x:.2f}E<br>Pred: %{z:.2f} C<extra></extra>',
        colorbar: colorbarCommon
    };

    const traceErr = {
        z: stats.err2D,
        x: globalConfig.lons,
        y: globalConfig.lats,
        type: 'heatmap',
        colorscale: 'RdBu',
        reversescale: true,
        zmid: 0,
        zmin: -stats.errLimit,
        zmax: stats.errLimit,
        hoverongaps: false,
        hovertemplate: 'Lat %{y:.2f}N, Lon %{x:.2f}E<br>Delta: %{z:+.3f} C<extra></extra>',
        colorbar: { ...colorbarCommon, title: { text: 'dC', side: 'top', font: { size: 10, color: '#8b949e' } } }
    };

    const probe = buildProbeTrace();
    const plotCfg = { responsive: true, displayModeBar: false };

    Plotly.react('true-map', [traceTrue, ...probe], makeMapLayout(), plotCfg);
    Plotly.react('pred-map', [tracePred, ...probe], makeMapLayout(), plotCfg);
    Plotly.react('error-map', [traceErr, ...probe], makeMapLayout(), plotCfg);

    bindMapClickHandlers();
    renderProfileChart(dIdx);
}

function exportCurrentSliceCSV() {
    if (!currentData || !globalConfig) return;
    const dIdx = parseInt(depthSlider.value, 10);
    const depth = globalConfig.depths[dIdx];
    const dateStr = dayIndexToIndianNumeric(loadedDayIdx).replaceAll('/', '-');
    const trueSlice = currentData.true[dIdx];
    const predSlice = currentData.pred[dIdx];

    const lines = ['date,depth_m,lat,lon,true_c,pred_c,error_c'];
    for (let r = 0; r < globalConfig.lats.length; r++) {
        for (let c = 0; c < globalConfig.lons.length; c++) {
            const tVal = trueSlice[r][c];
            const pVal = predSlice[r][c];
            if (tVal !== null && pVal !== null) {
                lines.push(`${dateStr},${depth},${globalConfig.lats[r]},${globalConfig.lons[c]},${tVal.toFixed(4)},${pVal.toFixed(4)},${(pVal - tVal).toFixed(4)}`);
            }
        }
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `oceanembed_${dateStr}_${depth}m.csv`;
    link.click();
    URL.revokeObjectURL(url);
}

// Event bindings
daySlider.addEventListener('input', (e) => {
    updateTemporalUI(parseInt(e.target.value, 10));
});

depthSlider.addEventListener('input', (e) => {
    renderDepth(parseInt(e.target.value, 10));
});

loadBtn.addEventListener('click', () => {
    loadDayData(daySlider.value);
});

calendarBtn.addEventListener('click', () => {
    try { datePicker.showPicker(); } catch (_) { datePicker.focus(); }
});

datePicker.addEventListener('change', (e) => {
    if (!e.target.value) return;
    const targetDay = isoDateToDayIndex(e.target.value);
    daySlider.value = targetDay;
    updateTemporalUI(targetDay);
    loadDayData(targetDay);
});

function applyTypedIndianDate() {
    const idx = ddmmyyyyToDayIndex(dateText.value);
    if (idx === null) {
        dateText.value = dayIndexToIndianNumeric(parseInt(daySlider.value, 10));
        return;
    }
    daySlider.value = idx;
    updateTemporalUI(idx);
    loadDayData(idx);
}

dateText.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        e.preventDefault();
        applyTypedIndianDate();
    }
});

dateText.addEventListener('blur', applyTypedIndianDate);

resetProbeBtn.addEventListener('click', () => {
    probedPoint = null;
    renderDepth(depthSlider.value);
});

exportBtn.addEventListener('click', exportCurrentSliceCSV);

// Initialize
fetchConfig().then(() => loadDayData(0));
