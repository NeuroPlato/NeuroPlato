const renderer = createRenderer(atlas);
const brain = createCortex3D(mesh);
let selected = 5;
async function mount() {
  const root = element.querySelector('.np-source');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = 'loading';
  const draw = await renderer;
  if (!root.isConnected) return;
  const one = selector => root.querySelector(selector);
  const range = one('.np-time input'), wipe = one('.np-wipe');
  const button = one('.np-play'), gain = one('select');
  const step = Number(root.dataset.ms);
  const data = JSON.parse(root.dataset.series);
  const fields = data.fields.map(([unit, bytes]) => {
    const raw = atob(bytes), values = new Int8Array(raw.length);
    for (let j = 0; j < raw.length; j++) values[j] = raw.charCodeAt(j);
    return {values, unit};
  });
  const canvases = Array.from(root.querySelectorAll('canvas'));
  const labels = Array.from(root.querySelectorAll('figcaption'), el => el.textContent);
  const pair = canvases.length === 2;
  const other = document.createElement('canvas');
  const n = mesh.k * 2;
  let layer = 0, timer;
  brain.pin = null;
  function render(target, values, limit) {
    if (!brain.render(target, values, limit, canvases[0].clientWidth)) {
      const lateral = Float32Array.from(brain.lateral, id => values[id]);
      draw(target, lateral, 1 / limit);
      target.dataset.renderer = 'static';
    }
  }
  function paint() {
    if (!root.isConnected) return;
    selected = range.valueAsNumber;
    const time = Math.round((selected + .5) * step) + ' ms';
    one('output').textContent = time;
    range.setAttribute('aria-valuetext', time);
    const start = selected * n;
    const maps = fields.map(({values, unit}) =>
      Float32Array.from(values.subarray(start, start + n), v => v * unit));
    const diff = layer === 2;
    const limit = (diff ? data.residual : data.limit) / gain.value;
    one('.np-min').textContent = '−' + limit.toFixed(3);
    one('.np-max').textContent = '+' + limit.toFixed(3) + ' a.u.';
    const [a,b] = canvases;
    if (diff) {
      render(a, maps[1].map((m,j) => m - maps[0][j]), limit);
    } else {
      render(a, maps[0], limit);
      if (pair && !layer) render(b, maps[1], limit);
      if (layer === 1) {
        render(other, maps[1], limit);
        const g = a.getContext('2d'), x = Math.round(a.width * wipe.valueAsNumber / 100);
        g.save();
        g.beginPath();g.rect(x,0,a.width,a.height);g.clip();
        g.clearRect(0,0,a.width,a.height);g.drawImage(other,0,0,a.width,a.height);
        g.restore();
        g.fillStyle = '#174c7f';g.fillRect(x-3,0,6,a.height);
        g.fillStyle = '#fff';g.fillRect(x-1,0,2,a.height);
      }
    }
    let text = brain.enabled ? 'Drag to rotate · scroll or pinch to zoom · select a vertex' : 'Static lateral view · WebGL unavailable';
    const id = brain.pin;
    if (id !== null) {
      const m = maps[maps.length - 1][id], p = maps[0][id];
      text = brain.tag(id) + '   ·   ' + (pair ? 'P ' + p.toFixed(3) + '   M ' + m.toFixed(3) + '   Δ ' + (m-p).toFixed(3) : 'M ' + m.toFixed(3));
    }
    one('.np-pick').textContent = text;
    if (pair) {
      const score = data.sensor.length ? 'Mean sensor r ' + data.sensor[selected].toFixed(3) + '   ·   ' : '';
      one('.np-score').textContent = score + 'Source r ' + data.source[selected+1].toFixed(3) +
        '   ·   Full second ' + data.source[0].toFixed(3) + '\nAll r values use image contrasts after removing the across-image mean.';
    }
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    button.textContent = 'Play';
    button.setAttribute('aria-label','Play time course');
  }
  function configure() {
    pause();
    for (const b of root.querySelectorAll('[data-layer]')) b.setAttribute('aria-pressed',String(+b.dataset.layer === layer));
    one('figcaption').textContent = layer === 1 ? 'Predicted  |  Measured' : layer === 2 ? 'Measured − predicted' :
      labels[0];
    if (pair) canvases[1].parentElement.hidden = layer !== 0;
    wipe.hidden = layer !== 1;
    for (const target of canvases) {
      brain.bind(target, layer === 1 ? {
        get: () => wipe.valueAsNumber/100,
        set: v => { wipe.value = Math.round(v*100);paint(); }
      } : null);
    }
    one('.np-detail').textContent = 'Signed source amplitude after removing the mean over ' + root.dataset.count + ' images at each channel. ' +
      'Red is positive and blue negative. Grey marks sources below 20% of the limit.';
    paint();
  }
  brain.controls(one('.np-angles'), paint);
  for (const b of root.querySelectorAll('[data-layer]')) b.onclick = () => {layer = +b.dataset.layer;configure()};
  button.onclick = () => {
    if (timer) return pause();
    button.textContent = 'Pause';
    button.setAttribute('aria-label','Pause time course');
    timer = setInterval(() => {
      if (!root.isConnected || !root.offsetWidth || document.hidden) return pause();
      range.value = (range.valueAsNumber + 1) % (Number(range.max) + 1);
      paint();
    }, 160);
  };
  range.oninput = () => { pause(); paint(); };
  wipe.oninput = gain.onchange = paint;
  range.value = selected;
  configure();
  root.dataset.ready = 'true';
}
mount();
if (typeof watch === 'function') watch('value', mount);
else new MutationObserver(mount).observe(element, {childList:true, subtree:true});
