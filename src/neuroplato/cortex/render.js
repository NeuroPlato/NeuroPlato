// Rasterize the same three-source interpolation, lighting and HCP outlines as the Lab.
async function createRenderer(atlas) {
  const {w, h, cw, ch} = atlas;
  function unpack(encoded, Type) {
    return new Type(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
  }
  async function image(src) {
    const img = new Image();
    img.src = src;
    await img.decode();
    return img;
  }
  const [shade, lines] = await Promise.all([image(atlas.shade), image(atlas.lines)]);
  const pixels = unpack(atlas.pix, Uint32Array);
  const ids = unpack(atlas.idx, Uint16Array);
  const weights = unpack(atlas.wt, Uint8Array);
  const canvas = document.createElement('canvas');
  canvas.width = cw;
  canvas.height = ch;
  const plane = canvas.getContext('2d');
  const field = plane.createImageData(cw, ch);
  // Blue is negative, red positive. Below 20% of the limit the cortex stays grey.
  const stops = [[5,48,97],[33,102,172],[67,147,195],[146,197,222],[209,229,240],[247,247,247],[253,219,199],[244,165,130],[214,96,77],[178,24,43],[103,0,31]];
  const colors = Array.from({length:511}, (_, i) => {
    const x = (i-255)/255, u = 5+5*x, k = Math.min(9, Math.floor(u));
    return Math.abs(x) < .2 ? [179,184,189] : stops[k].map((v, c) => Math.round(v+(stops[k+1][c]-v)*(u-k)));
  });
  return function draw(target, values, scale) {
    if(target.width!==w){target.width=w;target.height=h}
    for (let q = 0, j = 0; q < pixels.length; q++, j += 3) {
      const value = values[ids[j]] * weights[j] + values[ids[j+1]] * weights[j+1]
                  + values[ids[j+2]] * weights[j+2];
      const rgb = colors[Math.max(0, Math.min(510, 255+Math.round(value*scale)))];
      const at = 4 * pixels[q];
      field.data[at] = rgb[0];
      field.data[at+1] = rgb[1];
      field.data[at+2] = rgb[2];
      field.data[at+3] = 255;
    }
    plane.putImageData(field, 0, 0);
    const ctx = target.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(canvas, 0, 0, w, h);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(shade, 0, 0);
    ctx.globalCompositeOperation = 'multiply';
    ctx.drawImage(shade, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(lines, 0, 0);
    // The original outline omits three labels of small, visible parcels.
    ctx.font = 'bold 19px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 5;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(30,32,48,.85)';
    ctx.fillStyle = 'white';
    for (const [name,x,y] of atlas.labels) {
      ctx.strokeText(name,x,y);
      ctx.fillText(name,x,y);
    }
  };
}
