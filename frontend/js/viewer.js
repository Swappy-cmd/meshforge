import * as THREE from '../vendor/three.module.js';
import { OrbitControls } from '../vendor/addons/controls/OrbitControls.js';

const C_BASE = new THREE.Color(0x9fb0c8);
const C_SEL  = new THREE.Color(0xff9f40);
const C_GHOST= new THREE.Color(0x4c9aff);

export class Viewer {
  constructor(el){
    this.el = el;
    this.mode = 'orbit';          // orbit | brush | rect | measure
    this.brushRadius = 4;         // mm
    this.selected = new Set();
    this.faceCentroids = null;
    this.measurePoints = [];
    this.onSelectionChange = () => {};
    this.onMeasure = () => {};
    this._initScene();
    this._initEvents();
    this._animate();
  }

  _initScene(){
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0f1115);

    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100000);
    this.camera.position.set(120, -140, 90);
    this.camera.up.set(0,0,1);                 // Z-up, print convention

    this.renderer = new THREE.WebGLRenderer({antialias:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.el.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;

    this.scene.add(new THREE.AmbientLight(0xffffff, 1.5));
    const k = new THREE.DirectionalLight(0xffffff, 2.2); k.position.set(1,-1,1.4);
    this.scene.add(k);
    const f = new THREE.DirectionalLight(0x88aaff, 0.8); f.position.set(-1,1,-0.4);
    this.scene.add(f);

    this.grid = new THREE.GridHelper(200, 20, 0x3a4150, 0x252a33);
    this.grid.rotation.x = Math.PI/2;
    this.scene.add(this.grid);
    this.axes = new THREE.AxesHelper(30);
    this.scene.add(this.axes);

    this.group = new THREE.Group();
    this.scene.add(this.group);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    this.measureGroup = new THREE.Group();
    this.scene.add(this.measureGroup);

    new ResizeObserver(() => this._resize()).observe(this.el);
    this._resize();
  }

  _resize(){
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if(!w || !h) return;
    this.camera.aspect = w/h; this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _animate(){
    requestAnimationFrame(()=>this._animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  // --- geometry ---------------------------------------------------------
  setMesh(payload, {ghost=null}={}){
    this.clearMesh();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(payload.positions,3));
    g.setAttribute('normal',   new THREE.Float32BufferAttribute(payload.normals,3));
    const colors = new Float32Array(payload.positions.length);
    g.setAttribute('color', new THREE.Float32BufferAttribute(colors,3));
    g.computeBoundingSphere(); g.computeBoundingBox();

    this.material = new THREE.MeshStandardMaterial({
      vertexColors:true, roughness:0.62, metalness:0.05,
      side:THREE.DoubleSide, flatShading:false });
    this.mesh = new THREE.Mesh(g, this.material);
    this.group.add(this.mesh);

    this.wire = new THREE.LineSegments(
      new THREE.WireframeGeometry(g),
      new THREE.LineBasicMaterial({color:0x4c9aff, transparent:true, opacity:0.22}));
    this.wire.visible = false;
    this.group.add(this.wire);

    this.faceCount = payload.face_count;
    this.payload = payload;
    this._computeCentroids();
    this._paint();

    if(ghost) this.setGhost(ghost);
    return payload;
  }

  setGhost(payload){
    this.clearGhost();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(payload.positions,3));
    g.setAttribute('normal',   new THREE.Float32BufferAttribute(payload.normals,3));
    this.ghost = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
      color:C_GHOST, transparent:true, opacity:0.30, side:THREE.DoubleSide,
      depthWrite:false }));
    this.group.add(this.ghost);
  }

  clearGhost(){
    if(this.ghost){ this.group.remove(this.ghost);
      this.ghost.geometry.dispose(); this.ghost.material.dispose();
      this.ghost = null; }
  }

  clearMesh(){
    this.clearGhost();
    for(const o of [this.mesh, this.wire]){
      if(o){ this.group.remove(o); o.geometry.dispose(); o.material.dispose(); }
    }
    this.mesh = this.wire = null;
    this.selected.clear(); this.faceCentroids = null;
    this.clearMeasure();
  }

  _computeCentroids(){
    const p = this.mesh.geometry.attributes.position.array;
    const n = this.faceCount;
    const c = new Float32Array(n*3);
    for(let f=0; f<n; f++){
      const i = f*9;
      c[f*3  ] = (p[i  ]+p[i+3]+p[i+6])/3;
      c[f*3+1] = (p[i+1]+p[i+4]+p[i+7])/3;
      c[f*3+2] = (p[i+2]+p[i+5]+p[i+8])/3;
    }
    this.faceCentroids = c;
  }

  _paint(){
    if(!this.mesh) return;
    const col = this.mesh.geometry.attributes.color;
    const a = col.array;
    for(let f=0; f<this.faceCount; f++){
      const c = this.selected.has(f) ? C_SEL : C_BASE;
      for(let v=0; v<3; v++){
        const i = (f*3+v)*3;
        a[i]=c.r; a[i+1]=c.g; a[i+2]=c.b;
      }
    }
    col.needsUpdate = true;
  }

  // --- view controls -----------------------------------------------------
  fit(){
    if(!this.mesh) return;
    const bb = this.mesh.geometry.boundingBox;
    const c = bb.getCenter(new THREE.Vector3());
    const size = bb.getSize(new THREE.Vector3()).length() || 100;
    this.controls.target.copy(c);
    this.camera.position.set(c.x + size*0.75, c.y - size*0.85, c.z + size*0.6);
    this.camera.near = size/1000; this.camera.far = size*100;
    this.camera.updateProjectionMatrix();
    this.grid.scale.setScalar(Math.max(size/100, 0.25));
    this.controls.update();
  }
  resetCamera(){ this.fit(); }
  setWireframe(on){ if(this.wire) this.wire.visible = on; }
  setShaded(on){ if(this.material){ this.material.wireframe = !on; } }
  setMeshVisible(on){ if(this.mesh) this.mesh.visible = on; }
  setGridVisible(on){ this.grid.visible = on; this.axes.visible = on; }
  setGhostVisible(on){ if(this.ghost) this.ghost.visible = on; }

  // --- selection ---------------------------------------------------------
  setMode(m){
    this.mode = m;
    this.controls.enabled = (m === 'orbit');
    this.el.style.cursor = m === 'orbit' ? 'grab'
      : (m === 'measure' ? 'crosshair' : 'cell');
  }
  clearSelection(){ this.selected.clear(); this._paint(); this.onSelectionChange(); }
  selectAll(){
    for(let f=0; f<this.faceCount; f++) this.selected.add(f);
    this._paint(); this.onSelectionChange();
  }
  invertSelection(){
    const n = new Set();
    for(let f=0; f<this.faceCount; f++) if(!this.selected.has(f)) n.add(f);
    this.selected = n; this._paint(); this.onSelectionChange();
  }
  get selectionArray(){ return [...this.selected].sort((a,b)=>a-b); }

  _ndc(e){
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX-r.left)/r.width)*2-1;
    this.pointer.y = -((e.clientY-r.top)/r.height)*2+1;
    return this.pointer;
  }

  _pick(e){
    if(!this.mesh) return null;
    this.raycaster.setFromCamera(this._ndc(e), this.camera);
    const hits = this.raycaster.intersectObject(this.mesh, false);
    return hits.length ? hits[0] : null;
  }

  _brushAt(hit, erase){
    // every face whose centroid is within brushRadius of the hit point
    const p = hit.point, r2 = this.brushRadius*this.brushRadius;
    const c = this.faceCentroids;
    for(let f=0; f<this.faceCount; f++){
      const dx=c[f*3]-p.x, dy=c[f*3+1]-p.y, dz=c[f*3+2]-p.z;
      if(dx*dx+dy*dy+dz*dz <= r2){ erase ? this.selected.delete(f)
                                         : this.selected.add(f); }
    }
    if(this.brushRadius <= 0) erase ? this.selected.delete(hit.faceIndex)
                                    : this.selected.add(hit.faceIndex);
  }

  _rectSelect(a, b, erase){
    if(!this.mesh) return;
    const r = this.renderer.domElement.getBoundingClientRect();
    const x0=Math.min(a.x,b.x), x1=Math.max(a.x,b.x);
    const y0=Math.min(a.y,b.y), y1=Math.max(a.y,b.y);
    const v = new THREE.Vector3(), c = this.faceCentroids;
    for(let f=0; f<this.faceCount; f++){
      v.set(c[f*3], c[f*3+1], c[f*3+2]).project(this.camera);
      const sx = (v.x*0.5+0.5)*r.width + r.left;
      const sy = (-v.y*0.5+0.5)*r.height + r.top;
      if(sx>=x0 && sx<=x1 && sy>=y0 && sy<=y1 && v.z<1){
        erase ? this.selected.delete(f) : this.selected.add(f);
      }
    }
  }

  // --- measurement -------------------------------------------------------
  clearMeasure(){
    this.measurePoints = [];
    while(this.measureGroup.children.length){
      const o = this.measureGroup.children.pop();
      o.geometry?.dispose(); o.material?.dispose();
      this.measureGroup.remove(o);
    }
  }

  _addMeasurePoint(p){
    const size = (this.mesh?.geometry.boundingSphere?.radius || 50)*0.012;
    const s = new THREE.Mesh(new THREE.SphereGeometry(size, 12, 12),
                             new THREE.MeshBasicMaterial({color:0xff9f40}));
    s.position.copy(p); this.measureGroup.add(s);
    this.measurePoints.push(p.clone());
    if(this.measurePoints.length === 2){
      const [a,b] = this.measurePoints;
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([a,b]),
        new THREE.LineBasicMaterial({color:0xff9f40}));
      this.measureGroup.add(line);
      this.onMeasure(a.toArray(), b.toArray(), a.distanceTo(b));
    } else if(this.measurePoints.length > 2){
      this.clearMeasure(); this._addMeasurePoint(p);
    }
  }

  // --- events ------------------------------------------------------------
  _initEvents(){
    const cv = this.renderer.domElement;
    let painting = false, rectStart = null;
    const rubber = document.getElementById('rubber');

    cv.addEventListener('pointerdown', (e)=>{
      if(this.mode === 'orbit') return;
      if(e.button !== 0) return;
      cv.setPointerCapture(e.pointerId);
      if(this.mode === 'measure'){
        const h = this._pick(e); if(h) this._addMeasurePoint(h.point);
        return;
      }
      if(this.mode === 'rect'){
        rectStart = {x:e.clientX, y:e.clientY};
        const r = this.el.getBoundingClientRect();
        rubber.style.display='block';
        rubber.style.left=(e.clientX-r.left)+'px';
        rubber.style.top=(e.clientY-r.top)+'px';
        rubber.style.width='0px'; rubber.style.height='0px';
        return;
      }
      painting = true;
      const h = this._pick(e);
      if(h){ this._brushAt(h, e.shiftKey || e.altKey); this._paint();
             this.onSelectionChange(); }
    });

    cv.addEventListener('pointermove', (e)=>{
      if(rectStart){
        const r = this.el.getBoundingClientRect();
        const x0=Math.min(rectStart.x,e.clientX), y0=Math.min(rectStart.y,e.clientY);
        rubber.style.left=(x0-r.left)+'px'; rubber.style.top=(y0-r.top)+'px';
        rubber.style.width=Math.abs(e.clientX-rectStart.x)+'px';
        rubber.style.height=Math.abs(e.clientY-rectStart.y)+'px';
        return;
      }
      if(!painting || this.mode !== 'brush') return;
      const h = this._pick(e);
      if(h){ this._brushAt(h, e.shiftKey || e.altKey); this._paint();
             this.onSelectionChange(); }
    });

    const end = (e)=>{
      if(rectStart){
        this._rectSelect(rectStart, {x:e.clientX,y:e.clientY},
                         e.shiftKey || e.altKey);
        this._paint(); this.onSelectionChange();
        rectStart = null; rubber.style.display='none';
      }
      painting = false;
    };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
  }
}
