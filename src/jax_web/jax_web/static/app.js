// JAX dashboard: one WebSocket (state in, commands out), the desk view overlay, buttons.
import { cellRect, offsetToPixel, pickCell } from './reachmap.js';
import { View3D } from './view3d.js';
import { confirmInit, initCmd, initCtl, renderCtl, showCtl } from './ctl.js';

const $ = (id) => document.getElementById(id);
const STAGES = ['raise', 'settle', 'push', 'grasp', 'return', 'done'];
const PRESSURE_FULL_N = 3.0;            // bar height 100 %
// can_node's per-motor Block (jax_can ak45_guard.hpp) -> footer status line
const AK_BLOCK = {
  None: ['정상', 'ok'], NotArmed: ['Init 전', 'warn'], Released: ['힘 풀림', 'warn'], NeedsRearm: ['Init 필요', 'warn'],
  EStop: ['STOP', 'bad'], NoFeedback: ['피드백 없음', 'bad'], MotorError: ['모터 에러', 'bad'],
  OverTemp: ['과열', 'bad'],
};
const LOST_AFTER_MS = 1500;             // no state for this long -> connection lost (server sends 15 Hz)
const REPLY_MS = 4000;

const clientId = (() => {               // kept across reconnects of this tab: the server cancels a grasp
  const fresh = () => Math.random().toString(36).slice(2) + Date.now().toString(36);   // only if it stays gone
  try {
    let id = sessionStorage.getItem('jax_client');
    if (!id) { id = fresh(); sessionStorage.setItem('jax_client', id); }
    return id;
  } catch (e) { return fresh(); }
})();

let ws = null, lastMsg = 0, lost = true, st = null, source = 'vision', replyTimer = 0;
let lastStage = '';                     // last stage seen while running (a failed result names no stage)
const busy = new Set();                 // commands waiting for their reply
const view3d = new View3D($('view3d'));

// ------------------------------------------------------------------ connection
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws?client=${clientId}`);
  ws.onopen = () => { lastMsg = performance.now(); };
  ws.onmessage = (e) => {
    lastMsg = performance.now();
    const m = JSON.parse(e.data);
    if (m.type === 'state') { setLost(false); render(m); }
    else if (m.type === 'reply') showReply(m);
  };
  ws.onclose = () => { setLost(true); setTimeout(connect, 1000); };
}

setInterval(() => {
  if (ws && ws.readyState === WebSocket.OPEN && performance.now() - lastMsg > LOST_AFTER_MS) ws.close();
  if (!ws || ws.readyState !== WebSocket.OPEN) setLost(true);
}, 250);

function setLost(v) {
  if (v === lost) return;
  lost = v;
  document.body.classList.toggle('lost', v);
  $('stop').classList.toggle('down', v);
  if (v) busy.clear();
  else $('video').src = '/video.mjpg?' + Date.now();        // the old stream died with the server / link
}

function send(cmd) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  ws.send(JSON.stringify(cmd));
  busy.add(cmd.cmd);
  if (st) render(st);
  return true;
}

// ------------------------------------------------------------------ buttons
$('stop').addEventListener('click', () => send({ cmd: 'stop' }));
$('reset').addEventListener('click', () => send({ cmd: 'reset' }));
// the map has one job at a time: '' the manual grasp's cube | 'cube' put the simulator's cube there | 'target' where to
// put the held cube down
let mapFor = '', target = null;
function setMap(v) {
  mapFor = v;
  $('place-open').classList.toggle('on', v === 'cube');
  $('target-open').classList.toggle('on', v === 'target');
  $('manual').hidden = !v && source !== 'manual';
  $('manual').classList.toggle('no-yaw', v === 'target');
  if (v) checkReach();
}
function setTarget(t) {
  target = t;
  $('target-open').textContent = t ? `${num(t.dx, 2)}, ${num(t.dy, 2)} ✕` : '놓을 곳';
  $('grasp').textContent = t ? '잡아서 놓기' : '잡기';
  view3d.setTarget(t && targetBase());
  drawReach();
}
const tableDz = () => (47.25 - (parseFloat($('table-cm').value) || 47.25)) / 100;
// document frame -> base_link: base x = 0.01 - y, base y = x
const targetBase = () => [0.01 - (0.26 + target.dy), -0.285 + target.dx, 0.765 + tableDz()];
function place() {
  if (mapFor !== 'cube' || (st && st.mode !== 'SIM')) return;
  send({ cmd: 'place', dx: parseFloat($('dx').value) || 0, dy: parseFloat($('dy').value) || 0, yaw: parseFloat($('yaw').value) || 0 });
}
$('place-open').addEventListener('click', () => setMap(mapFor === 'cube' ? '' : 'cube'));
$('target-open').addEventListener('click', () => {            // pressed with a target and the map shut: forget it
  if (target && mapFor !== 'target') setTarget(null);
  else setMap(mapFor === 'target' ? '' : 'target');
});
function put() { if (target) send({ cmd: 'put', dx: target.dx, dy: target.dy }); }
$('put').addEventListener('click', put);
let thenPut = false;                      // "잡아서 놓기": the put follows a successful grasp
for (const k of ['dx', 'dy', 'yaw']) $(k).addEventListener('change', place);
$('init').addEventListener('click', () => {      // the simulator asks nothing; skip_table: the control page's checkbox
  if ((st && st.mode === 'SIM') || confirmInit()) send(initCmd());
});

// shoulder axis -> table top: sent with Init (checked against the camera) and with every grasp (the hand is moved)
const TABLE_CM = 47.25, tableIn = $('table-cm');
try { tableIn.value = localStorage.getItem('jax_table_cm') || TABLE_CM; } catch (e) { /* private mode */ }
function tableChanged() {
  const v = parseFloat(tableIn.value);
  tableIn.classList.toggle('off', v !== TABLE_CM);
  try { localStorage.setItem('jax_table_cm', tableIn.value); } catch (e) { /* private mode */ }
  if (tableIn.checkValidity() && Number.isFinite(v)) view3d.setTable((TABLE_CM - v) / 100);
  if (target) view3d.setTarget(targetBase());
}
tableIn.addEventListener('input', tableChanged);
const upIn = $('hand-up');                // the hand this much higher over the table than the model puts it
try { upIn.value = localStorage.getItem('jax_hand_up_mm') || upIn.value; } catch (e) { /* private mode */ }
upIn.addEventListener('input', () => { try { localStorage.setItem('jax_hand_up_mm', upIn.value); } catch (e) { /* private mode */ } });
$('cancel').addEventListener('click', () => send({ cmd: 'cancel' }));
$('lower').addEventListener('click', () => {
  if (confirm('팔이 올라온 길을 거꾸로 내려옵니다. 쥔 큐브는 집은 자리에 놓습니다.\n그 길에 손이나 물건이 없나요?')) send({ cmd: 'lower' });
});
$('calibrate').addEventListener('click', () => {
  if (confirm('팔을 들어 세 곳에서 손 위치를 카메라로 재고 내려옵니다 (약 40초).\n책상에서 큐브와 물건을 치웠나요? 전원 스위치에 손을 두세요.')) send({ cmd: 'calibrate', table_cm: parseFloat($('table-cm').value) });
});
let noPressure = null;                    // until chosen: on for the real robot (its pads read 0), off in the simulator
$('no-pressure').addEventListener('change', () => { noPressure = $('no-pressure').checked; });
$('release').addEventListener('click', () => {
  if (confirm('팔을 손으로 받쳤나요? 힘이 풀려 떨어집니다.\n(손의 서보는 그대로 버팁니다)')) send({ cmd: 'release' });
});
$('grasp').addEventListener('click', () => {
  const cmd = { cmd: 'grasp', source, table_cm: parseFloat($('table-cm').value), hand_up_mm: parseFloat($('hand-up').value), no_pressure: $('no-pressure').checked, grip: parseFloat($('grip').value) };
  lastStage = '';
  if (source === 'manual') {
    for (const k of ['dx', 'dy', 'yaw']) cmd[k] = parseFloat($(k).value) || 0;
    if (reach.ok === false) {                      // robot_service would refuse it (same check, /reachable)
      alert(`dx ${cmd.dx}, dy ${cmd.dy}: 모델 학습 범위 밖이라 robot_service 가 거부합니다 — 지도의 초록 칸 안으로`);
      return;
    }
  }
  thenPut = !!target;
  send(cmd);
});

// manual offsets the model accepts (reach_mask_v65): the map from /reach.json, the exact answer from /reachable
const reach = { grid: null, ok: null, seq: 0 };
function drawReach(hover) {
  const cv = $('reach-map'), g = reach.grid;
  if (!cv || !g) return;
  const c = cv.getContext('2d'), W = cv.width, H = cv.height;
  const dx = parseFloat($('dx').value) || 0, dy = parseFloat($('dy').value) || 0;
  c.clearRect(0, 0, W, H);
  for (let i = 0; i < g.gx.length; i++) for (let j = 0; j < g.gy.length; j++) {
    const r = cellRect(g, W, H, i, j);
    c.fillStyle = g.valid[i][j] ? 'rgba(52,199,89,0.45)' : 'rgba(255,255,255,0.05)';
    c.fillRect(r.x, r.y, r.w - 1, r.h - 1);
    if (g.valid[i][j] && Math.abs(g.gx[i] - dx) < 1e-6 && Math.abs(g.gy[j] - dy) < 1e-6) {
      c.fillStyle = '#0a84ff'; c.fillRect(r.x, r.y, r.w - 1, r.h - 1);
    }
  }
  if (hover && hover.valid) {
    const r = cellRect(g, W, H, hover.i, hover.j);
    c.strokeStyle = '#fff'; c.lineWidth = 2; c.strokeRect(r.x + 1, r.y + 1, r.w - 3, r.h - 3);
  }
  if (target) {
    const q = offsetToPixel(g, W, H, target.dx, target.dy);
    c.strokeStyle = '#ff9f0a'; c.lineWidth = 5; c.strokeRect(q.x - 12, q.y - 12, 24, 24);
  }
  const p = offsetToPixel(g, W, H, dx, dy);
  c.fillStyle = reach.ok === false ? '#ff453a' : '#fff';
  c.beginPath(); c.arc(p.x, p.y, 5, 0, 2 * Math.PI); c.fill();
}
// pick a cell on the map: the offsets become that cell's centre (a cell the model was not trained on is not taken)
function cellAt(e) {
  const cv = $('reach-map'), b = cv.getBoundingClientRect();
  return reach.grid && pickCell(reach.grid, cv.width, cv.height, (e.clientX - b.left) * cv.width / b.width,
                                (e.clientY - b.top) * cv.height / b.height);
}
$('reach-map').addEventListener('pointermove', (e) => drawReach(cellAt(e)));
$('reach-map').addEventListener('pointerleave', () => drawReach());
$('reach-map').addEventListener('click', (e) => {
  const cell = cellAt(e);
  if (!cell) return;
  if (!cell.valid) {
    return;
  }
  if (mapFor === 'target') { setTarget({ dx: cell.dx, dy: cell.dy }); setMap(''); return; }
  $('dx').value = cell.dx; $('dy').value = cell.dy;
  checkReach();
  place();
});
async function checkReach() {
  const seq = ++reach.seq, dx = parseFloat($('dx').value) || 0, dy = parseFloat($('dy').value) || 0;
  try {
    const r = await (await fetch(`/reachable?dx=${dx}&dy=${dy}`)).json();
    if (seq !== reach.seq) return;
    reach.ok = r.ok;
  } catch (e) { reach.ok = null; }
  drawReach();
}
fetch('/reach.json').then((r) => r.json()).then((g) => { reach.grid = g; checkReach(); }).catch(() => {});
for (const k of ['dx', 'dy']) $(k).addEventListener('input', checkReach);
for (const el of $('source').children) el.addEventListener('click', () => setSource(el.dataset.v));

// main view <-> control page (remembered per tab)
function setTab(v) {
  document.body.classList.toggle('ctlv', v === 'ctl');
  for (const el of $('tabs').children) el.classList.toggle('on', el.dataset.v === v);
  try { sessionStorage.setItem('jax_tab', v); } catch (e) { /* private mode */ }
  if (v === 'main') view3d.update && st && view3d.update(st);
  else showCtl();
}
for (const el of $('tabs').children) el.addEventListener('click', () => setTab(el.dataset.v));
initCtl(send, () => st);
tableChanged();
try { setTab(sessionStorage.getItem('jax_tab') || 'main'); } catch (e) { setTab('main'); }

function setSource(v) {
  source = v;
  for (const el of $('source').children) el.classList.toggle('on', el.dataset.v === v);
  $('manual').hidden = v !== 'manual' && !mapFor;
}

function showReply(m) {
  if (m.cmd === 'grasp_result') { busy.delete('grasp'); busy.delete('lower'); busy.delete('put'); busy.delete('calibrate'); if (thenPut && m.ok) { thenPut = false; setTimeout(put, 300); } else thenPut = false; }
  else busy.delete(m.cmd);
  const el = $('reply');
  // a grasp result message already starts with its stage ("done: cube held up ...")
  el.textContent = m.cmd === 'grasp_result' ? (m.message || m.stage) : m.message ? `${m.cmd}: ${m.message}` : m.cmd;
  el.className = 'reply ' + (m.ok ? 'ok' : 'bad');
  clearTimeout(replyTimer);
  replyTimer = setTimeout(() => { el.textContent = ''; el.className = 'reply'; }, REPLY_MS);
  if (st) render(st);
}

// ------------------------------------------------------------------ state -> page
const num = (v, d) => {                 // typographic minus; no "-0.0"
  const t = v.toFixed(d);
  return (/^-0(\.0*)?$/.test(t) ? t.slice(1) : t).replace('-', '−');
};
function dot(el, cls) { el.querySelector('i').className = cls; }

// the real robot's next step, in words (header): stack -> can0/can_node -> Init -> marker
function nextStep(s) {
  const sk = s.host && s.host.stack, c0 = s.host && s.host.can0, can = s.can;
  if (sk && sk.state === 'stopped') return ['스택 꺼짐', 'bad'];
  if (c0 && (!c0.exists || !c0.up)) return ['can0 꺼짐', 'bad'];
  if ((sk && (sk.missing || []).includes('can_node')) || s.stale.can) return ['can_node 없음', 'bad'];
  const fb = s.ctl_stale && !s.ctl_stale.fb ? s.ak45_fb || [] : [];
  const deaf = fb.filter((r) => r.age === null || r.cur === null).map((r) => r.id);
  if (deaf.length) return [`AK45 ${deaf.join(', ')} 피드백 없음`, 'bad'];
  if (can.estop) return ['STOP', 'bad'];
  if (!can.armed) return ['Init 필요', ''];
  if (!s.camera) return ['카메라 영상 없음', 'bad'];
  return ['준비됨', 'ok'];
}

function render(s) {
  st = s;
  const real = s.mode !== 'SIM';
  document.body.classList.toggle('real', real);
  if (real && source === 'sim_truth') setSource('vision');
  if (real && mapFor === 'cube') setMap('');
  const mode = $('d-mode');
  mode.querySelector('span').textContent = s.mode;
  dot(mode, real ? 'warn' : 'ok');

  const can = s.can;
  dot($('d-can'), s.stale.can || can.level === 'none' || can.level === 'error' ? 'bad'
    : can.level === 'warn' ? 'warn' : 'ok');
  dot($('d-armed'), s.stale.can ? '' : can.estop ? 'bad' : can.armed ? 'ok' : '');
  const g = s.grasp;
  if (g.running) lastStage = g.stage;
  dot($('d-grasp'), g.running ? 'warn' : !g.last ? '' : g.last.success ? 'ok'
    : g.last.stage === 'canceled' ? 'warn' : 'bad');
  // what each dot means (hover) and the one next step, in words
  mode.title = real ? '실물 로봇 모드 — 노랑은 "실제 로봇" 표시 (고장 아님)' : 'MuJoCo 시뮬';
  const notArmed = Object.values(can.motors || {}).some((b) => b === 'NotArmed' || b === 'Released' || b === 'NeedsRearm');
  $('d-can').title = s.stale.can || can.level === 'none' ? 'can_node 응답 없음'
    : can.level === 'error' ? 'CAN 오류 (버스·모터)' : can.level === 'warn'
      ? (notArmed ? 'AK45 가 아직 arm 안 됨 — Init 하면 초록' : 'CAN 경고 (제어 탭 AK45 표)') : 'CAN 정상';
  $('d-armed').title = s.stale.can ? '' : can.estop ? 'STOP 상태 (내리기 / 힘 풀기 / Init)' : can.armed ? 'armed' : 'arm 안 됨 — Init 필요';
  $('d-grasp').title = g.running ? `잡는 중: ${g.stage}` : g.last ? `마지막 잡기: ${g.last.message}` : '';
  const [hint, hcls] = real ? nextStep(s) : ['', ''];
  $('hint').textContent = hint;
  $('hint').className = 'hint ' + hcls;

  const armed = !s.stale.can && can.armed && !can.estop;
  const mark = $('init-mark');
  mark.textContent = busy.has('init') ? '…' : armed ? '✓' : '';
  mark.className = busy.has('init') ? 'warn' : 'ok';
  $('init-only').textContent = initCmd().skip_servos ? '팔만' : '';
  const stm = s.stm || {}, strip = $('stm');
  document.body.classList.toggle('stm', !!(stm.lost || stm.was_lost));
  strip.className = stm.lost ? '' : 'warn';
  strip.textContent = stm.lost ? 'STM 응답 없음 — 손은 화면과 다를 수 있습니다' + (stm.was_lost ? ' (STM 을 리셋하세요)' : '')
    : stm.was_lost ? 'STM 이 다시 응답합니다 — 손이 움직일 수 있으니 치우고 Init (팔에만 힘 끄기)' : '';
  const graspBusy = g.running || busy.has('grasp') || busy.has('lower') || busy.has('put') || busy.has('calibrate');
  if (noPressure === null) $('no-pressure').checked = real;
  const cal = s.calibration || {};
  $('cal-mark').textContent = cal.done ? '✓' : '';
  $('cal-mark').className = 'ok';
  $('calibrate').title = cal.text || '';
  $('calibrate').disabled = graspBusy || s.stale.can || !can.armed || can.estop;
  // 내리기 / 힘 풀기 beside STOP, always there: red after a STOP and whenever the arm stands up and nothing runs, else grey
  const isUp = !s.stale.ak45 && s.ak45_deg.some((v) => v !== null && Math.abs(v) > 5);
  const canLower = !s.stale.can && can.armed && (can.estop || (isUp && !graspBusy));
  for (const id of ['lower', 'release']) $(id).disabled = !canLower;
  $('init').disabled = graspBusy || busy.has('init');
  $('reset').disabled = graspBusy || busy.has('reset');
  $('place-open').disabled = graspBusy;
  $('target-open').disabled = graspBusy;
  $('put').disabled = graspBusy || !target || s.stale.can || !can.armed;
  $('grasp').disabled = graspBusy;
  $('cancel').disabled = !graspBusy;
  for (const id of ['init', 'reset', 'grasp', 'cancel', 'lower', 'release', 'put', 'calibrate']) $(id).classList.toggle('busy', busy.has(id));

  // stage bar: raise settle push grasp return done
  const segs = $('stage').children;
  const at = STAGES.indexOf(g.running ? g.stage : lastStage);
  const failed = !g.running && g.last && !g.last.success;
  const done = !g.running && g.last && g.last.success;
  for (let i = 0; i < segs.length; i++) {
    segs[i].className = done ? 'd' : !g.running && !failed ? ''
      : i < at ? 'd' : i === at ? (failed ? 'f' : 'n') : '';
  }
  $('stage-name').textContent = g.running ? g.stage : g.last ? g.last.stage : '';
  $('stage-t').textContent = g.running || g.last ? `${g.t.toFixed(1)} s` : '';

  // footer: AK45 tiles and pressure
  for (const tile of document.querySelectorAll('footer [data-ak]')) {
    const i = +tile.dataset.ak, v = s.ak45_deg[i], blk = can.motors[String(i + 1)];
    tile.querySelector('span').textContent = v === null || v === undefined ? '—' : `${num(v, 1)}°`;
    tile.classList.toggle('stale', s.stale.ak45);
    const sm = tile.querySelector('small');
    sm.className = s.stale.can || !blk ? '' : blk === 'None' ? 'ok'
      : blk === 'NotArmed' || blk === 'Released' ? '' : blk === 'NeedsRearm' ? 'warn' : 'bad';
    sm.title = blk || '';
    // status line from can_node (/can/status + /can/ak45/feedback): there before Init, when the angle is not
    const fb = !s.ctl_stale.fb && (s.ak45_fb || []).find((r) => r.id === i + 1);
    const [txt, cls] = s.stale.can ? ['can_node 없음', 'bad'] : AK_BLOCK[blk] || [blk || '상태 없음', 'bad'];
    const parts = [`<b class="${cls}">${txt}</b>`];
    if (fb) {                                       // pos / cur are null without feedback (NaN from can_node)
      if (fb.err) parts.push(`<b class="bad">에러 ${fb.err}</b>`);
      if (fb.age === null || fb.cur === null) parts.push('<b class="bad">피드백 없음</b>');
      else {
        if (fb.age > 0.2) parts.push('<b class="bad">피드백 끊김</b>');
        parts.push(`<b class="${fb.temp >= 75 ? 'warn' : ''}">${fb.temp}°C</b>`, `${fb.cur.toFixed(2)} A`);
      }
    }
    tile.querySelector('.d').innerHTML = parts.join(' · ');
  }
  const p = $('pressure');
  p.classList.toggle('grip', s.grip);
  p.classList.toggle('stale', s.stale.pressure);
  [...p.children].forEach((bar, i) => {
    const f = s.pressure_n[i] || 0;
    bar.style.height = `${Math.max(4, Math.min(100, (f / PRESSURE_FULL_N) * 100))}%`;
    bar.title = `${f.toFixed(2)} N`;
  });

  // desk view: tag + overlay
  const c = s.cube;
  $('cube-tag').innerHTML = c.valid
    ? `<b>(${num(c.x, 3)}, ${num(c.y, 3)})</b> · ${num(c.yaw, 1)}° · <span style="color:var(--ok)">●</span>`
    : (s.camera ? '<span style="color:var(--dim)">●</span>' : '');
  renderInfo(s);
  drawOverlay(s);
  view3d.update(s);
  if (s.host) renderCtl(s, busy);
}

// ------------------------------------------------------------------ under the picture: camera, cube, surroundings
const inReach = (dx, dy) => {
  const g = reach.grid;
  if (!g) return null;
  const near = (a, v) => a.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(a[b] - v) ? i : b), 0);
  return !!g.valid[near(g.gx, dx)][near(g.gy, dy)];
};
function renderInfo(s) {
  const v = s.vision_info || {}, c = s.cube, has = (x) => x !== null && x !== undefined;
  const tile = (k, t, cls = '') => `<div><b>${k}</b><em class="${cls}">${t}</em></div>`;
  const entered = parseFloat($('table-cm').value), dx = c.x + 0.285, dy = c.y - 0.26;
  const off = has(v.table_cm) && Number.isFinite(entered) && Math.abs(v.table_cm - entered) > 1;
  const cal = s.calibration || {};
  $('info').innerHTML = tile('카메라', s.camera && has(v.fps) ? `${v.fps.toFixed(0)} Hz` : '없음', !s.camera ? 'bad' : v.fps < 20 ? 'warn' : '')
    + tile('큐브', c.valid ? `${num(100 * dx, 1)}, ${num(100 * dy, 1)} cm` : '안 보임', !c.valid || inReach(dx, dy) === false ? 'bad' : 'ok')
    + tile('책상', has(v.table_cm) ? `${v.table_cm.toFixed(1)} cm` : '—', off ? 'bad' : '')
    + tile('보정', cal.done ? cal.text.replace('보정됨: ', '').replace(/왼쪽 |가운데 |오른쪽 | mm/g, '').replace(/못 잼/g, '—').replace(/, /g, ' / ') + ' mm' : '안 함', cal.done ? 'ok' : 'warn');
}

// ------------------------------------------------------------------ overlay: cube top faces on the image
function rotate(q, v) {                 // quaternion (x, y, z, w) * v
  const [x, y, z, w] = q, [a, b, c] = v;
  const ix = w * a + y * c - z * b, iy = w * b + z * a - x * c, iz = w * c + x * b - y * a, iw = -x * a - y * b - z * c;
  return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
}
const yawQuat = (deg) => { const h = deg * Math.PI / 360; return [0, 0, Math.sin(h), Math.cos(h)]; };

function topFace(p, q, half) {
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => {
    const r = rotate(q, [sx * half, sy * half, half]);
    return [p[0] + r[0], p[1] + r[1], p[2] + r[2]];
  });
}

function drawOverlay(s) {
  const svg = $('overlay'), img = $('video'), cp = s.camera_pose;
  const W = svg.clientWidth, H = svg.clientHeight;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (!cp || !cp.K || !s.camera || !img.naturalWidth) { svg.innerHTML = ''; return; }
  const K = cp.K, nw = img.naturalWidth, nh = img.naturalHeight;
  const k = Math.min(W / nw, H / nh), ox = (W - nw * k) / 2, oy = (H - nh * k) / 2, toImg = nw / K.w;
  const qi = [-cp.q[0], -cp.q[1], -cp.q[2], cp.q[3]];         // base -> optical
  const project = (pt) => {
    const o = rotate(qi, [pt[0] - cp.p[0], pt[1] - cp.p[1], pt[2] - cp.p[2]]);
    if (o[2] <= 0.05) return null;
    return [ox + (K.fx * o[0] / o[2] + K.cx) * toImg * k, oy + (K.fy * o[1] / o[2] + K.cy) * toImg * k];
  };
  const poly = (pts, color) => {
    const px = pts.map(project);
    if (px.some((v) => !v)) return '';
    return `<polygon points="${px.map((v) => v.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`;
  };
  const half = view3d.cubeHalf;
  let out = '';
  if (s.cube.valid && s.cube.base) out += poly(topFace(s.cube.base, yawQuat(s.cube.yaw), half), 'var(--ok)');
  if (s.cube_used) out += poly(topFace(s.cube_used.p, s.cube_used.q, half), '#ff9a2e');
  if (target) out += poly(topFace(targetBase(), yawQuat(0), half), '#ff9f0a');
  svg.innerHTML = out;
}

$('video').src = '/video.mjpg';
connect();
