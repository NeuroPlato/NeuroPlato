// Orthographic fsaverage viewer shared by Lab and Gradio. One offscreen GL
// context serves both hemispheres and all linked canvases within a viewer.
function createCortex3D(mesh) {
  const {n,k,regions,names}=mesh, pi=Math.PI, canvas=document.createElement('canvas');
  const bound=(v,a,b)=>Math.max(a,Math.min(b,v));
  const unpack=(s,A)=>{const v=atob(s), b=new Uint8Array(v.length);for(let i=0;i<v.length;i++)b[i]=v.charCodeAt(i);return new A(b.buffer)};
  const lateral=unpack(mesh.lateral,Uint16Array);
  const order=unpack(mesh.order,Uint16Array);
  const coords=mesh.parts.map(p=>({
    v:Float32Array.from(unpack(p.xyz,Int16Array),x=>x/100),
    f:unpack(p.faces,Uint16Array),pairs:unpack(p.pairs,Uint16Array),
    normal:unpack(p.normal,Int8Array),sulc:unpack(p.sulc,Uint8Array),
    roi:unpack(p.area,Uint8Array),parcels:unpack(p.parcels,Uint8Array)
  }));
  let gl,program,view,base,yaw,pitch,zoom,pin=null,drawAgain=()=>{},revision=0,last=-1;
  const vertex=`#version 300 es
    layout(location=0) in vec3 pos;
    layout(location=1) in vec3 normal;
    layout(location=2) in float sulc;
    layout(location=3) in float roi;
    layout(location=4) in float value;
    uniform mat3 basis;
    uniform vec2 scale;
    out float a,light;
    out vec4 areaA,areaB;
    void main(){
      vec3 p=basis*pos;
      gl_Position=vec4(p.xy*scale,-p.z/180.,1.);
      light=(.82+.18*sulc)*(.69+.35*max(0.,dot(basis*normal,normalize(vec3(-.28,.46,1.)))));
      a=value;
      areaA=1.-step(vec4(.25),abs(vec4(1,2,3,4)-roi));
      areaB=1.-step(vec4(.25),abs(vec4(5,6,7,8)-roi));
    }`;
  const fragment=`#version 300 es
    precision highp float;
    in float a,light;
    in vec4 areaA,areaB;
    uniform int idpass;
    out vec4 color;
    const vec3 scaleRGB[11]=vec3[11](vec3(5,48,97),vec3(33,102,172),vec3(67,147,195),vec3(146,197,222),vec3(209,229,240),vec3(247,247,247),vec3(253,219,199),vec3(244,165,130),vec3(214,96,77),vec3(178,24,43),vec3(103,0,31));
    void main(){
      float most=0.;int code=0;
      for(int i=0;i<7;i++){
        float x=i<4?areaA[i]:areaB[i-4];
        if(x>most){most=x;code=i+1;}
      }
      if(idpass==1){
        color=vec4(most>=.5?float(code)/255.:0.,gl_FragCoord.z,0.,1.);
        return;
      }
      float w=clamp(fwidth(most),.003,.5);
      float edge=(1.-smoothstep(.4,1.2,abs(most-.5)/w));
      float u=5.+5.*clamp(a,-1.,1.);int k=min(9,int(u));
      vec3 rgb=mix(scaleRGB[k],scaleRGB[k+1],u-float(k))/255.;
      float soft=clamp(fwidth(a),.002,.05);
      rgb=mix(vec3(.70,.72,.74),rgb,smoothstep(.2-soft,.2+soft,abs(a)));
      if(areaB.w>.5)rgb=vec3(.70,.72,.74);
      vec3 shaded=rgb*light;
      float lum=dot(shaded,vec3(.2126,.7152,.0722));
      vec3 stroke=lum>.56?vec3(.11,.14,.18):vec3(.98);
      color=vec4(mix(shaded,stroke,edge*.78),1.);
    }`;
  function initialize(){
    gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:true,antialias:true,depth:true});
    if(!gl)return;
    program=gl.createProgram();
    for(const [src,type] of [[vertex,gl.VERTEX_SHADER],[fragment,gl.FRAGMENT_SHADER]]){
      const shader=gl.createShader(type);
      gl.shaderSource(shader,src);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader)
    }
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    for(const d of coords){
      d.vao=gl.createVertexArray();gl.bindVertexArray(d.vao);
      const buf=(t,data)=>{const b=gl.createBuffer();gl.bindBuffer(t,b);gl.bufferData(t,data,gl.STATIC_DRAW);return b};
      buf(gl.ELEMENT_ARRAY_BUFFER,d.f);
      d.a=new Float32Array(n);
      for(const [i,x,dim,type,norm] of [[0,d.v,3,gl.FLOAT,false],[1,d.normal,3,gl.BYTE,true],[2,d.sulc,1,gl.UNSIGNED_BYTE,true],[3,d.roi,1,gl.UNSIGNED_BYTE,false],[4,d.a,1,gl.FLOAT,false]]){
        const b=buf(gl.ARRAY_BUFFER,x);
        if(i===4)d.dynamic=b;
        gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,dim,type,norm,0,0)
      }
    }
    gl.enable(gl.DEPTH_TEST);gl.enable(gl.SCISSOR_TEST);gl.disable(gl.DITHER);
    gl.clearColor(0,0,0,0);last=-1
  }
  try{initialize()}catch(e){console.warn('Cortical 3D view unavailable',e.message);gl=null}
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();gl=null;drawAgain()});
  canvas.addEventListener('webglcontextrestored',()=>{initialize();drawAgain()});
  function preset(key){
    view=key==='reset'?'lateral':key;
    if(key==='reset')pin=null;
    base=({lateral:[-pi/2,pi/2],medial:[pi/2,-pi/2],posterior:[0,0],ventral:[0,0]})[view];
    yaw=0;pitch=view==='ventral'?-pi/2:0;zoom=1;revision++
  }
  preset('lateral');
  // Projection matrices use anatomical RAS coordinates. Left hemisphere on top.
  function camera(d,side){
    const az=base[side]+yaw,s=Math.sin(az),c=Math.cos(az),t=Math.sin(pitch),u=Math.cos(pitch);
    d.mat=new Float32Array([c,-s*t,s*u, s,c*t,-c*u, 0,u,t]);
    // Orthographic fit to each rotated hemisphere; no data-dependent rescaling.
    const v=d.v,m=d.mat,xy=d.screen ||= new Float32Array(v.length);
    let w=1,h=1;
    for(let i=0;i<v.length;i+=3){
      const x=v[i],y=v[i+1],z=v[i+2];
      xy[i]=x*m[0]+y*m[3];xy[i+1]=x*m[1]+y*m[4]+z*m[7];xy[i+2]=x*m[2]+y*m[5]+z*m[8];
      w=Math.max(w,Math.abs(xy[i]));h=Math.max(h,Math.abs(xy[i+1]))
    }
    d.scale=Math.min(.938/w,.606/h)*zoom;
    for(let i=0;i<v.length;i+=3){
      xy[i]=.5+xy[i]*d.scale/2;xy[i+1]=.5-xy[i+1]*d.scale*.75
    }
  }
  // Frontmost ray/triangle intersection. The ray is parallel to the
  // camera z axis. Screen barycentric weights recover the depth and
  // the nearest sampled source of the hit triangle.
  function hit(side,x,y){
    const {f,screen:v,pairs,roi}=coords[side];if(!v)return null;
    let nearest=-Infinity,idx=-1;
    for(let i=0;i<f.length;i+=3){
      const a=3*f[i],b=3*f[i+1],c=3*f[i+2];
      if(x<Math.min(v[a],v[b],v[c])||x>Math.max(v[a],v[b],v[c])||y<Math.min(v[a+1],v[b+1],v[c+1])||y>Math.max(v[a+1],v[b+1],v[c+1]))continue;
      const ux=v[b]-v[a],uy=v[b+1]-v[a+1],vx=v[c]-v[a],vy=v[c+1]-v[a+1],det=ux*vy-uy*vx;
      if(Math.abs(det)<1e-12)continue;
      const u=((x-v[a])*vy-(y-v[a+1])*vx)/det,w=(ux*(y-v[a+1])-uy*(x-v[a]))/det,l=1-u-w;
      if(Math.min(u,w,l)<-1e-5)continue;
      const depth=l*v[a+2]+u*v[b+2]+w*v[c+2];
      if(depth<=nearest)continue;
      nearest=depth;idx=-1;
      if((roi[a/3]===8?l:0)+(roi[b/3]===8?u:0)+(roi[c/3]===8?w:0)>.5)continue;
      let dist=Infinity;
      for(let j=i;j<i+3;j++){
        const z=f[j];
        for(const q of z<k?[z]:[pairs[(z-k)*2],pairs[(z-k)*2+1]]){
          if(roi[q]===8)continue;
          const r=((v[q*3]-x)*2)**2+((v[q*3+1]-y)*4/3)**2+((v[q*3+2]-nearest)*coords[side].scale)**2;
          if(r<dist){dist=r;idx=q}
        }
      }
    }
    return {idx:idx<0?null:idx+k*side,depth:nearest}
  }
  const tag=id=>{const h=Math.floor(id/k),q=id%k,d=coords[h];return (h?'Right':'Left')+' · '+regions[d.parcels[q]]+' · v'+q};
  function drawPass(width,height,mask){
    const uniform=x=>gl.getUniformLocation(program,x);
    gl.uniform1i(uniform('idpass'),+mask);
    for(let h=0;h<2;h++){
      const d=coords[h],y=h?0:height/2;
      gl.viewport(0,y,width,height/2);gl.scissor(0,y,width,height/2);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      gl.bindVertexArray(d.vao);gl.uniformMatrix3fv(uniform('basis'),false,d.mat);
      gl.uniform2f(uniform('scale'),d.scale,d.scale*1.5);gl.drawElements(gl.TRIANGLES,d.f.length,gl.UNSIGNED_SHORT,0)
    }
  }
  // Use an occlusion-tested parcel pass once per camera pose. A label
  // anchors inside the largest visible patch and never covers another.
  let anchors=[];
  function annotate(){
    coords.forEach(camera);
    const w=150,h=100,b=new Uint8Array(w*h*8);
    drawPass(w,2*h,true);gl.readPixels(0,0,w,2*h,gl.RGBA,gl.UNSIGNED_BYTE,b);
    anchors=[];
    for(let side=0;side<2;side++){
      const buckets=Array.from({length:7},()=>[]);
      for(let j=0;j<w*h;j++){
        const id=b[(j+(1-side)*w*h)*4];
        if(id&&id<=7)buckets[id-1].push([j%w,h-1-Math.floor(j/w)])
      }
      for(const [i,points] of buckets.entries()){
        if(points.length<10)continue;
        let x=0,y=0;for(const pt of points){x+=pt[0];y+=pt[1]}
        x/=points.length;y/=points.length;
        const dist=a=>(a[0]-x)**2+(a[1]-y)**2;
        points.sort((a,b)=>dist(a)-dist(b));
        anchors.push({side,i,points})
      }
    }
    last=revision
  }
  function render(target,values,limit,displayWidth=target.clientWidth){
    if(!gl||gl.isContextLost())return false;
    const w=displayWidth>340?840:displayWidth<205?420:600,h=w*4/3;
    if(canvas.width!==w){canvas.width=w;canvas.height=h}
    if(last!==revision)annotate();
    coords.forEach((d,side)=>{
      const {a,pairs}=d;
      for(let i=0;i<k;i++)a[i]=values[i+k*side]/limit;
      for(let i=k,j=0;i<n;i++,j+=2)a[i]=(a[pairs[j]]+a[pairs[j+1]])/2;
      gl.bindBuffer(gl.ARRAY_BUFFER,d.dynamic);gl.bufferSubData(gl.ARRAY_BUFFER,0,a)
    });
    drawPass(w,h,false);
    if(target.width!==w||target.height!==h){target.width=w;target.height=h}
    const g=target.getContext('2d');g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,w,h);g.drawImage(canvas,0,0);
    g.setTransform(w/600,0,0,w/600,0,0);
    const small=displayWidth<220, font=small?27:20;
    g.font='600 '+font+'px Arial';g.textAlign='left';g.fillStyle='#425263';g.lineWidth=5;g.lineJoin='round';g.strokeStyle='#fff';
    for(let j=0;j<2;j++){const s=(j?'RH':'LH');g.strokeText(s,9,26+j*400);g.fillText(s,9,26+j*400)}
    g.textAlign='center';g.textBaseline='middle';g.fillStyle='#fff';g.strokeStyle='rgba(20,26,33,.92)';
    const boxes=[];
    for(const {side,i,points} of anchors){
      const text=names[i],wide=g.measureText(text).width+9;
      for(const [u,v] of points){
        const x=bound(u*4+2,wide/2+2,598-wide/2),y=bound(v*4+2,font*.6,400-font*.6)+400*side;
        if(boxes.some(r=>Math.abs(r.x-x)<(r.w+wide)/2&&Math.abs(r.y-y)<font+5))continue;
        boxes.push({x,y,w:wide});g.strokeText(text,x,y);g.fillText(text,x,y);break
      }
    }
    if(pin!==null){
      const side=Math.floor(pin/k),j=3*(pin%k),q=coords[side].screen,x=q[j],y=q[j+1];
      if(x>0&&x<1&&y>0&&y<1&&hit(side,x,y).depth-q[j+2]<2.5){
        g.beginPath();g.arc(x*600,(y+side)*400,12,0,2*pi);g.strokeStyle='#fff';g.lineWidth=7;g.stroke();g.strokeStyle='#132a47';g.lineWidth=3;g.stroke()
      }
    }
    g.setTransform(1,0,0,1,0,0);target.dataset.renderer='webgl2';
    return true
  }
  let raf=0,toolbar;
  function update(){
    if(toolbar){
      toolbar.hidden=!gl;
      for(const b of toolbar.querySelectorAll('button[data-view]'))if(b.dataset.view!=='reset')b.setAttribute('aria-pressed',String(view===b.dataset.view));
    }
    drawAgain()
  }
  function schedule(){
    revision++;
    if(!raf)raf=requestAnimationFrame(()=>{raf=0;update()})
  }
  function rotate(dx,dy){yaw+=dx;pitch+=dy;view='custom';schedule()}
  function magnify(f){zoom=bound(zoom*f,.7,3.5);schedule()}
  function controls(root,redraw){
    toolbar=root;drawAgain=redraw;
    root.classList.add('np-angles');
    root.setAttribute('role','group');root.setAttribute('aria-label','Cortical view');
    root.hidden=!gl;
    root.innerHTML=['Lateral','Medial','Posterior','Ventral','Reset'].map(s=>'<button type="button" data-view="'+s.toLowerCase()+'"'+(s==='Reset'?'':' aria-pressed="'+(view===s.toLowerCase())+'"')+'>'+s+'</button>').join('');
    root.onclick=e=>{const b=e.target.closest('[data-view]');if(b){preset(b.dataset.view);update()}}
  }
  function bind(el,swipe=null){
    if(!gl)return;
    if(el._npAbort)el._npAbort.abort();
    const ctrl=el._npAbort=new AbortController();
    const on=(type,fn)=>el.addEventListener(type,fn,{signal:ctrl.signal,passive:false});
    el.tabIndex=0;el.style.touchAction='none';el.style.cursor='grab';
    const active=new Map();
    let start,moved,sliding=false;
    const distance=()=>{const [a,b]=active.values();return Math.hypot(a.x-b.x,a.y-b.y)||1};
    const pos=e=>({x:e.clientX,y:e.clientY});
    const fraction=e=>{const r=el.getBoundingClientRect();return [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]};
    on('pointerdown',e=>{
      if(e.button!==0)return;
      e.stopPropagation();el.setPointerCapture(e.pointerId);
      active.set(e.pointerId,pos(e));
      if(active.size===1){
        start=pos(e);moved=false;
        sliding=swipe&&Math.abs(fraction(e)[0]-swipe.get())*el.clientWidth<16;
        el.style.cursor=sliding?'ew-resize':'grabbing'
      }else{moved=true;sliding=false}
    });
    on('pointermove',e=>{
      const old=active.get(e.pointerId);if(!old)return;
      if(active.size===2){
        const before=distance();active.set(e.pointerId,pos(e));magnify(distance()/before);return
      }
      if(active.size!==1)return;
      if(!moved&&Math.hypot(e.clientX-start.x,e.clientY-start.y)<3)return;
      moved=true;active.set(e.pointerId,pos(e));
      if(sliding)swipe.set(bound(fraction(e)[0],0,1));
      else rotate((e.clientX-old.x)*pi/el.clientWidth,(old.y-e.clientY)*pi/el.clientWidth)
    });
    const clear=e=>{active.delete(e.pointerId);if(!active.size)el.style.cursor='grab'};
    on('pointercancel',clear);on('lostpointercapture',clear);
    on('pointerup',e=>{
      if(!active.has(e.pointerId))return;
      if(active.size===1&&!moved&&!sliding){
        const [x,y]=fraction(e),side=y<.5?0:1;
        const id=hit(side,x,y*2-side)?.idx??null;
        pin=pin===id?null:id;update()
      }
      clear(e)
    });
    on('wheel',e=>{e.preventDefault();magnify(Math.exp(-bound(e.deltaY*(e.deltaMode?10:1),-180,180)*.0025))});
    on('keydown',e=>{
      if(e.target!==el)return;
      const delta={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,.15],ArrowDown:[0,-.15]}[e.key];
      if(delta)rotate(...delta);
      else if(['+','=','-'].includes(e.key))magnify(e.key==='-'?1/1.2:1.2);
      else if(e.key==='Home'){preset('reset');update()}
      else if(e.key==='Escape'){pin=null;update()}
      else if(e.key==='Enter'){pin=pin===null?hit(0,.5,.5).idx:null;update()}
      else return;
      e.preventDefault();e.stopPropagation()
    })
  }
  function release(el){
    if(el?._npAbort){el._npAbort.abort();el.style.touchAction='';el.style.cursor=''}
  }
  function focus(side,area){
    const d=coords[side],candidates=[];
    for(let i=0;i<k;i++)if(d.roi[i]===area+1)candidates.push(i);
    if(!candidates.length)return;
    const centre=[0,1,2].map(j=>candidates.reduce((s,i)=>s+d.v[3*i+j],0)/candidates.length);
    const dist=i=>centre.reduce((s,x,j)=>s+(x-d.v[3*i+j])**2,0);
    candidates.sort((a,b)=>dist(a)-dist(b));
    for(const angle of area===0?['medial','posterior','lateral','ventral']:area===5?['ventral','lateral','medial','posterior']:['lateral','medial','posterior','ventral']){
      preset(angle);camera(d,side);
      const i=candidates.find(v=>hit(side,d.screen[3*v],d.screen[3*v+1]).depth-d.screen[3*v+2]<1);
      if(i!==undefined){pin=i+side*k;update();return}
    }
    pin=candidates[0]+side*k;update()
  }
  return {get enabled(){return !!gl&&!gl.isContextLost()},get pin(){return pin},set pin(v){pin=v},
          zone:id=>coords[Math.floor(id/k)].roi[id%k],get pose(){return view},lateral,order,tag,focus,render,controls,bind,release,preset}
}
