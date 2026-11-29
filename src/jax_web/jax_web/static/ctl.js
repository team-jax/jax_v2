// Control page (2026-11-29): can0, the robot stack, Init, one joint by hand, AK45 feedback, pressure, command results.
// The server checks every command again (jax_web.commands): joint limits refuse, they never clamp.
import { View3D } from './view3d.js';

const $ = (id) => document.getElementById(id);
const esc = (t) => String(t ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const PAD_NAMES = ['가운데 첫', '옆 첫', '엄지 첫', '(미연결)', '(미연결)', '(미연결)'];
const GRIP_RAW = 0x48;                    // ~0.3 N (HANDOFF A6)
const GROUPS = { ak45: 'AK45 (팔)', finger: '손가락 서보 0–5', servo: '손목·회전 서보 6–9' };

let rows = [], send = null, getState = null, lastLog = '', view = null, cameraTouched = false;
const NODE_NAMES = {
  can_node: 'can_node', robot_state_publisher: 'TF(rsp)', realsense2_camera_node: '카메라', vision_node: 'vision',
  ak45_node: 'ak45', finger_node: 'finger', servo_node: 'servo', init_service: 'init', robot_service: 'robot',
  joint_state_merger: 'joint_states',
};

// Init for both pages: the table height check can be skipped (camera mount not set yet: "table not seen")
const skipTable = () => !!($('skip-table') && $('skip-table').checked);
// arm only (servo calibration). On the real robot it is on until the user says otherwise: a plain Init sends all ten
// servos at once to zeros that are not all confirmed. In the simulator there is nothing to calibrate.
let servosTouched = false;
const skipServos = () => !!($('skip-servos') && $('skip-servos').checked);
export const initCmd = () => ({ cmd: 'init', skip_table: skipTable(), skip_servos: skipServos() });

// the control page's 3D view: made the first time the page is shown (a second WebGL view costs only when used)
export function showCtl() {
  if (!view) view = new View3D($('view3d-ctl'), { ghost: true });
  const s = getState && getState();
  if (s) { view.update(s); updateGhost(s); }
}

function current(s) {
  const cur = {};
  if (s && s.joints) for (const [k, v] of Object.entries(s.joints)) cur[k] = deg(v);
  return Object.assign(cur, (s && s.servo_deg) || {});
}

// ghost = the actual pose with the changed (not yet sent) sliders applied; hidden when nothing is changed
function updateGhost(s) {
  if (!view) return;
  const dirty = [...document.querySelectorAll('#joints .jrow')].filter((el) => el.querySelector('input[type=number]').classList.contains('dirty'));
  if (!dirty.length) { view.setGhost(null); return; }
  const j = {};
  for (const [k, v] of Object.entries(current(s))) j[k] = (v * Math.PI) / 180;
  for (const el of dirty) {
    const d = parseFloat(el.querySelector('input[type=number]').value);
    if (Number.isFinite(d)) j[el.dataset.joint] = (d * Math.PI) / 180;
  }
  view.setGhost(j);
}

export async function initCtl(sendFn, stateFn) {
  send = sendFn; getState = stateFn;
  $('can-up').addEventListener('click', () => send({ cmd: 'can_up' }));
  const camera = () => $('stack-camera').checked;
  $('stack-camera').addEventListener('change', () => { cameraTouched = true; });
  $('stack-start').addEventListener('click', () => send({ cmd: 'stack_start', camera: camera() }));
  // stop / restart: the page's stack or one started in a terminal (stopped as Ctrl-C there would)
  const stopWarning = () => {
    const s = getState();
    const armed = s && s.can && s.can.armed && !s.stale.can;
    const ext = s && s.host && s.host.stack && s.host.stack.state === 'external';
    return (ext ? '터미널 등 밖에서 켠 스택입니다 (Ctrl-C 처럼 끕니다). ' : '') + (armed ? '팔이 arm 된 상태입니다. ' : '')
      + '스택을 끄면 can_node 가 멈춰 AK45 힘이 풀립니다 — 팔이 떨어집니다.\n팔을 받쳤나요?';
  };
  $('stack-stop').addEventListener('click', () => { if (confirm(stopWarning())) send({ cmd: 'stack_stop' }); });
  $('stack-restart').addEventListener('click', () => {
    if (confirm(stopWarning() + '\n\n끈 뒤 바로 다시 켭니다 (그 뒤 Init 다시).')) send({ cmd: 'stack_restart', camera: camera() });
  });
  $('init2').addEventListener('click', () => {
    if (confirm('Init: 팔이 늘어뜨린 자세(모든 관절 0°)인가요?\n' + (skipServos() ? '팔에만 힘이 들어갑니다 (서보는 움직이지 않음).'
      : '서보가 시작 자세로 한 번에 점프합니다 — 손을 치우고, 한 사람은 STOP 준비.')
      + (skipTable() ? '\n\n(책상 높이 확인 건너뜀)' : '')))
      send(initCmd());
  });
  try { $('skip-table').checked = sessionStorage.getItem('jax-skip-table') === '1'; } catch (e) { /* no storage */ }
  $('skip-table').addEventListener('change', () => {
    try { sessionStorage.setItem('jax-skip-table', $('skip-table').checked ? '1' : '0'); } catch (e) { /* no storage */ }
  });
  $('skip-servos').addEventListener('change', () => { servosTouched = true; });
  $('cal-save').addEventListener('click', () => {
    const c = (getState() || {}).servo_cal;
    if (c && confirm(`영점 10개를 ${c.file || 'preset.json'} 에 저장합니다 (다음 Init 부터 적용, 이전 파일은 .bak).`)) send({ cmd: 'preset_save' });
  });
  $('cal').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    const c = (getState() || {}).servo_cal, id = +b.dataset.id, r = c && c.rows.find((x) => x.id === id);
    if (!r) return;
    const step = +b.dataset.step, zero = Math.round((r.zero + step) * 10) / 10;
    if (!step && !confirm(`서보 ${id} (${calName(id)}) 에 힘을 넣습니다.\n위치를 알 수 없어 ${r.zero}° 로 최고 속도로 갑니다. 손을 치웠나요?`)) return;
    send({ cmd: 'servo', id, zero });
  });
  $('sync').addEventListener('click', () => {
    const cur = current(getState());
    for (const el of document.querySelectorAll('#joints .jrow')) {
      const v = cur[el.dataset.joint];
      if (v === undefined) continue;
      const [range, numIn] = el.querySelectorAll('input');
      range.value = numIn.value = v.toFixed(1);
      numIn.classList.remove('dirty');
    }
    updateGhost(getState());
  });
  try { rows = (await (await fetch('/joints.json')).json()).joints || []; } catch (e) { rows = []; }
  buildJoints();
}

function buildJoints() {
  const box = $('joints');
  box.innerHTML = '';
  for (const dev of ['ak45', 'finger', 'servo']) {
    const g = document.createElement('div');
    g.className = 'jgrp'; g.textContent = GROUPS[dev];
    box.append(g);
    for (const r of rows.filter((x) => x.dev === dev)) {
      const el = document.createElement('div');
      el.className = 'jrow';
      const v = Math.min(Math.max(0, r.lo), r.hi);
      el.innerHTML = `<span class="nm"><b>${r.kind === 'servo' ? `${r.id} · ${esc(calName(r.id))}` : esc(r.name)}</b><small>${r.kind === 'servo' ? esc(r.name) + ' · ' : ''}${esc(r.joint)}</small></span>
        <input type="range" min="${r.lo}" max="${r.hi}" step="0.5" value="${v}">
        <input type="number" min="${r.lo}" max="${r.hi}" step="0.5" value="${v}">
        <span class="now">—</span><button>보내기</button>`;
      const [range, numIn] = el.querySelectorAll('input');
      range.addEventListener('input', () => { numIn.value = range.value; numIn.classList.add('dirty'); updateGhost(getState()); });
      numIn.addEventListener('input', () => { range.value = numIn.value; numIn.classList.add('dirty'); updateGhost(getState()); });
      el.querySelector('button').addEventListener('click', () => {
        const deg = parseFloat(numIn.value);
        if (!Number.isFinite(deg)) return;
        if (deg < r.lo || deg > r.hi) { alert(`${r.name}: ${r.lo}…${r.hi}° 밖 (자르지 않고 거부)`); return; }
        if (!confirm(`${r.name} (${r.joint}) → ${deg}° 로 보냅니다. 팔 옆에 계신가요?`)) return;
        if (send({ cmd: 'joint', joint: r.joint, deg })) { numIn.classList.remove('dirty'); updateGhost(getState()); }
      });
      el.dataset.joint = r.joint;
      box.append(el);
    }
  }
}

// ---- servo calibration
const CAL_NAMES = ['가운데 첫', '옆 첫', '엄지 첫', '가운데 끝', '옆 끝', '엄지 끝', '엄지 회전', '손 비틀기', '손목 꺾기', '아래팔 비틀기'];
const calName = (id) => CAL_NAMES[id] || `서보 ${id}`;
const CAL_STEPS = [-5, -1, -0.5, 0.5, 1, 5];
let calRows = '';
function renderCal(s, busy) {
  if (!servosTouched) $('skip-servos').checked = s.mode === 'REAL';
  const c = s.servo_cal;
  if (!c) return;
  const key = c.rows.map((r) => r.id).join();
  if (key !== calRows) {
    calRows = key;
    $('cal').innerHTML = c.rows.map((r) => `<div class="crow" data-id="${r.id}"><b>${r.id}</b><span class="nm">${esc(calName(r.id))}<small>${esc(r.name)}</small></span>
      <button data-id="${r.id}" data-step="0" class="pw">힘 넣기</button><span class="z"></span>
      <span class="st">${CAL_STEPS.map((d) => `<button data-id="${r.id}" data-step="${d}">${d > 0 ? '+' : '−'}${Math.abs(d)}</button>`).join('')}</span><small class="w"></small></div>`).join('');
  }
  const armed = !s.stale.can && s.can.armed && !s.can.estop, off = !armed || s.grasp.running || busy.has('servo');
  for (const r of c.rows) {
    const el = $('cal').querySelector(`.crow[data-id="${r.id}"]`), on = armed && (s.servo_deg || {})[r.joint] !== undefined;
    el.classList.toggle('on', on);
    el.querySelector('.pw').textContent = on ? '힘 있음 ✓' : '힘 넣기';
    el.querySelector('.z').innerHTML = `${r.zero.toFixed(1)}°${r.zero !== r.saved ? `<small>저장 ${r.saved.toFixed(1)}°</small>` : ''}`;
    el.querySelector('.w').textContent = r.warn;
    el.querySelectorAll('button').forEach((b) => {
      const z = r.zero + +b.dataset.step;
      b.disabled = off || (+b.dataset.step !== 0 && (!on || z < 0 || z > 180));      // a trim only after it has power
    });
  }
  $('cal-note').textContent = c.error ? `preset.json 을 쓸 수 없음: ${c.error}` : !armed ? "먼저 Init ('팔에만 힘' 켠 채). 서보 명령은 그 전에는 막힙니다."
    : c.unsaved.length ? `저장 안 한 서보: ${c.unsaved.join(', ')} — Init 을 다시 하면 저장한 값으로 돌아갑니다` : `저장된 값과 같음${c.file ? ` · ${c.file}` : ' (JAX_PRESET 없음: 저장할 수 없음)'}`;
  $('cal-note').className = 'note' + (c.error ? ' bad' : c.unsaved.length ? ' warn' : '');
  $('cal-save').disabled = s.mode !== 'REAL' || !c.file || s.grasp.running || busy.has('preset_save');
  $('cal-save').textContent = s.mode === 'REAL' ? 'preset.json 저장' : '저장은 실물에서만';
  $('cal-dl').href = 'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify({ format: 'jax servo preset 1',
    saved: 'page', servo: Object.fromEntries(c.rows.map((r) => [r.id, { name: r.name, joint: r.joint, zero_deg: r.zero }])) }, null, 2));
}

const deg = (rad) => (rad * 180) / Math.PI;
function dot(el, cls) { el.querySelector('i').className = cls; }

export function renderCtl(s, busy) {
  const h = s.host || {}, c0 = h.can0, sk = h.stack;
  const shortQ = !!c0 && c0.up && (c0.qlen ?? 0) < 1000;      // up by hand with the default qlen 10: bursts drop frames
  dot($('c-can'), !c0 ? '' : !c0.exists ? 'bad' : c0.up ? (c0.state === 'ERROR-ACTIVE' && !shortQ && !c0.listen_only ? 'ok' : 'warn') : 'bad');
  $('c-can-d').textContent = !c0 ? '' : !c0.exists ? '없음 (USB-CAN 어댑터?)'
    : `${c0.up ? 'UP' : 'DOWN'}${c0.listen_only ? ' · 듣기 전용 (명령이 안 나감)' : ''} · ${c0.state || '?'} · ${c0.bitrate ? c0.bitrate / 1000 + ' kbit/s' : '—'} · txqueuelen ${c0.qlen ?? '?'}`;
  // a step already done reads as done (2026-11-29: the dimmed "can0 올리기" / blue "스택 켜기" still looked like the
  // next thing to press while can0 was up and the stack running)
  const canDone = !!c0 && c0.up && !shortQ && !c0.listen_only;
  $('can-up').textContent = c0 && c0.up && c0.listen_only ? '듣기 전용 풀기' : shortQ ? 'txqueuelen 1000 으로' : canDone ? 'can0 켜짐 ✓' : 'can0 올리기';
  $('can-up').classList.toggle('done', canDone);
  $('can-up').disabled = !c0 || !c0.exists || canDone || busy.has('can_up');
  const state = sk ? sk.state : 'none';
  // a launch keeps running when one node dies (can_node exits when can0 is down at start): name what is missing
  const missing = (sk && sk.missing) || [];
  dot($('c-stack'), missing.length ? 'bad' : state === 'running' ? 'ok' : state === 'external' ? 'warn' : '');
  $('c-stack-d').textContent = (state === 'running' ? `켜짐 (pid ${sk.pid})` : state === 'external' ? `밖에서 켜짐 (pid ${sk.pids.join(', ')})`
    : state === 'stopped' ? '꺼짐' : '이 web_node 는 스택을 다루지 않음')
    + (missing.length ? ` · ${missing.join(', ')} 없음 — can0 UP 확인 후 '다시 켜기'` : '');
  const up = state === 'running' || state === 'external', stackBusy = ['stack_start', 'stack_stop', 'stack_restart'].some((c) => busy.has(c));
  const stackDone = up && !missing.length;
  $('stack-start').textContent = stackDone ? '스택 켜짐 ✓' : up ? '스택 켜짐 (노드 빠짐 → 다시 켜기)' : '스택 켜기';
  $('stack-start').classList.toggle('go', state === 'stopped');
  $('stack-start').classList.toggle('done', up);
  $('stack-start').disabled = state !== 'stopped' || stackBusy || s.grasp.running;
  $('stack-stop').disabled = !up || stackBusy || s.grasp.running;
  $('stack-restart').disabled = !up || stackBusy || s.grasp.running;
  $('stack-camera').disabled = !sk;
  if (sk && !cameraTouched && sk.camera_default !== undefined) $('stack-camera').checked = sk.camera_default;
  // each launch node: green running, red not running (the camera only when it was asked for)
  const nodes = (sk && sk.nodes) || {};
  $('nodes').innerHTML = Object.entries(nodes).map(([n, on]) => {
    const off = !on && n === 'realsense2_camera_node' && sk.camera === false;      // camera:=false: off on purpose
    return `<span class="${on ? 'ok' : off ? '' : 'bad'}" title="${esc(n)}">${esc(NODE_NAMES[n] || n)}${off ? ' (꺼둠)' : ''}</span>`;
  }).join('');
  const log = sk && sk.log ? sk.log.join('\n') : '';
  if (log !== lastLog) { const pre = $('stack-log'); pre.textContent = log; pre.scrollTop = pre.scrollHeight; lastLog = log; }

  renderCal(s, busy);
  const armed = !s.stale.can && s.can.armed && !s.can.estop;
  const mark = $('init2-mark');
  mark.textContent = busy.has('init') ? '…' : s.can.estop && !s.stale.can ? 'STOP' : armed ? '✓ armed' : '';
  mark.className = busy.has('init') ? 'warn' : armed ? 'ok' : 'warn';
  $('init2').disabled = s.grasp.running || busy.has('init');

  // AK45 feedback
  const fb = s.ak45_fb || [];
  $('fb').innerHTML = fb.length && !s.ctl_stale.fb ? fb.map((r) => {
    let cls = 'ok', txt = '정상';
    const none = r.age === null || r.pos === null || r.cur === null;   // never heard from (null = NaN from can_node)
    if (r.err) { cls = 'bad'; txt = `에러 ${r.err}`; }
    else if (none) { cls = 'bad'; txt = '피드백 없음'; }
    else if (r.age > 0.2) { cls = 'bad'; txt = '끊김'; }
    else if (r.temp >= 75) { cls = 'warn'; txt = '뜨거움'; }
    return `<tr><td>AK45 ${r.id}</td><td class="${cls}">${txt}</td><td>${none ? '—' : r.pos.toFixed(1) + '°'}</td><td>${none ? '—' : r.cur.toFixed(2) + ' A'}</td>
      <td class="${r.temp >= 75 ? 'warn' : ''}">${none ? '—' : r.temp + ' °C'}</td><td class="${r.cmd ? 'ok' : 'dim'}">${r.cmd ? '가능' : '막힘'}</td></tr>`;
  }).join('') : '<tr><td colspan="6" class="dim">피드백 없음 — 스택(can_node)·can0·AK45 전원</td></tr>';

  // 3D (only once the page has been shown) + manual joints: current value
  if (view && document.body.classList.contains('ctlv')) { view.update(s); updateGhost(s); }
  const cur = current(s);
  for (const el of document.querySelectorAll('#joints .jrow')) {
    const v = cur[el.dataset.joint];
    el.querySelector('.now').textContent = v === undefined ? '—' : `${v.toFixed(1)}°`;
    el.querySelector('button').disabled = s.grasp.running;
  }

  // pressure: raw bytes (0..255) + N
  const raw = s.ctl_stale.raw ? null : s.pressure_raw;
  $('pads').innerHTML = PAD_NAMES.map((n, i) => {
    const b = raw ? raw[i] : null, f = s.stale.pressure ? null : s.pressure_n[i];
    return `<div class="pad${i > 2 ? ' off' : ''}"><span>${n}</span><span class="bar"><i class="${b !== null && b >= GRIP_RAW ? 'on' : ''}" style="width:${b === null ? 0 : (b / 255) * 100}%"></i></span>
      <span>${b === null ? '—' : '0x' + b.toString(16).padStart(2, '0')}${f === null || f === undefined ? '' : ' · ' + f.toFixed(2) + ' N'}</span></div>`;
  }).join('');

  // command results (newest first)
  const res = (s.results || []).slice().reverse();
  $('results').innerHTML = res.length ? res.map((r) => `<div><span>${r.t_ago.toFixed(0)}s 전</span><span>${esc(r.src)}</span>
    <span class="${!r.accepted ? 'bad' : r.reason ? 'warn' : 'ok'}">${r.accepted ? 'accepted' : 'rejected'}</span>
    <span>[${r.sent.join(', ')}]</span><span>${esc(r.reason)}</span></div>`).join('') : '<div>없음</div>';
}
