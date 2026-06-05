import React, { useEffect, useRef, useCallback, useState } from 'react'
import { useStore } from './store'

const API = 'http://localhost:8000'
const pct = v => `${(v * 100).toFixed(0)}%`
const trustColor = t => t >= 0.85 ? '#4ade80' : t >= 0.65 ? '#fbbf24' : '#f87171'
const riskColor  = r => r === 'LOW' ? '#4ade80' : r === 'MEDIUM' ? '#fbbf24' : '#f87171'
const gdColor    = d => d === 'approve' ? '#4ade80' : d === 'perturb' ? '#fbbf24' : '#f87171'

// ── 3D PERSPECTIVE SCENE (Tesla FSD style) ──────────────────────
function Scene3D({ sensorData, av2Data }) {
  const ref = useRef(null)
  const tick = useRef(0)

  const draw = useCallback(() => {
    const cv = ref.current; if (!cv) return
    const ctx = cv.getContext('2d')
    const W = cv.width, H = cv.height

    const sky = ctx.createLinearGradient(0,0,0,H*0.52)
    sky.addColorStop(0,'#020509'); sky.addColorStop(1,'#091422')
    ctx.fillStyle=sky; ctx.fillRect(0,0,W,H)
    const road=ctx.createLinearGradient(0,H*0.52,0,H)
    road.addColorStop(0,'#0f1318'); road.addColorStop(1,'#181c22')
    ctx.fillStyle=road; ctx.fillRect(0,H*0.52,W,H*0.48)

    const vp={x:W/2,y:H*0.52}

    // Lane lines
    ;[-2,-1,0,1,2].forEach(o=>{
      ctx.beginPath(); ctx.moveTo(vp.x+o*9,vp.y); ctx.lineTo(vp.x+o*130,H)
      ctx.strokeStyle=o===0?'rgba(255,255,255,0.055)':'rgba(255,255,255,0.03)'
      ctx.lineWidth=o===0?1:0.5; ctx.stroke()
    })

    // Animated dashes
    const dashOff=(tick.current*55)%80
    for(let y=vp.y+dashOff;y<H;y+=80){
      const p=(y-vp.y)/(H-vp.y)
      ctx.fillStyle=`rgba(255,255,100,${0.22*p})`
      ctx.fillRect(vp.x-p*3,y,p*6,Math.max(2,p*18))
    }

    // Road edges
    ;[[-1.9,'rgba(255,255,255,0.5)'],[1.9,'rgba(255,255,255,0.5)']].forEach(([o,c])=>{
      ctx.beginPath(); ctx.moveTo(vp.x+o*11,vp.y); ctx.lineTo(vp.x+o*230,H)
      ctx.strokeStyle=c; ctx.lineWidth=2; ctx.stroke()
    })

    // Stars
    for(let i=0;i<50;i++){
      const sx=(i*137.5)%W, sy=(i*73.1)%(H*0.46)
      ctx.fillStyle=`rgba(255,255,255,${0.15+0.25*Math.sin(tick.current*0.7+i)})`
      ctx.fillRect(sx,sy,1,1)
    }

    // Street lights
    ;[-1,1].forEach(side=>{
      for(let d=0;d<3;d++){
        const dep=0.2+d*0.28, sy=vp.y+dep*(H-vp.y)*0.9
        const sx=vp.x+side*(0.18+dep*0.18)*W, s=1-dep*0.6
        ctx.strokeStyle=`rgba(60,80,100,${0.5*s})`; ctx.lineWidth=2*s
        ctx.beginPath(); ctx.moveTo(sx,sy); ctx.lineTo(sx,sy-40*s); ctx.stroke()
        const lg=ctx.createRadialGradient(sx,sy-40*s,0,sx,sy-40*s,18*s)
        lg.addColorStop(0,`rgba(255,220,100,${0.85*s})`)
        lg.addColorStop(1,'rgba(255,180,60,0)')
        ctx.fillStyle=lg; ctx.beginPath(); ctx.arc(sx,sy-40*s,18*s,0,Math.PI*2); ctx.fill()
      }
    })

    // Actors
    const boxes=sensorData?.bev_boxes||[]
    const actors=boxes.map((box,i)=>{
      const relX=(box.cx-0.5)*2, relY=(0.5-box.cy)*2
      if(relY<0.05) return null
      const depth=relY
      const sy=vp.y+(1-depth)*(H-vp.y)*0.9
      const sx=vp.x+relX*(1-depth*0.7)*145
      const sc=Math.max(0.12,1-depth*0.83)
      return {...box,idx:i,sx,sy,sc,depth}
    }).filter(Boolean).sort((a,b)=>a.depth-b.depth)

    actors.forEach(a=>{
      const {sx,sy,sc}=a
      const bw=40*sc,bz=22*sc
      const col=a.is_pedestrian?'#fb923c':a.is_cyclist?'#fbbf24':'#e2e8f0'
      const glow=a.is_pedestrian?'rgba(251,146,60,0.28)':a.is_cyclist?'rgba(251,191,36,0.28)':'rgba(226,232,240,0.18)'

      ctx.fillStyle='rgba(0,0,0,0.3)'; ctx.beginPath()
      ctx.ellipse(sx,sy+4,bw*0.7,sc*6,0,0,Math.PI*2); ctx.fill()

      ctx.fillStyle=col+'18'; ctx.strokeStyle=col+'88'; ctx.lineWidth=sc*1.2
      ctx.beginPath(); ctx.moveTo(sx-bw,sy); ctx.lineTo(sx+bw,sy)
      ctx.lineTo(sx+bw,sy-bz); ctx.lineTo(sx-bw,sy-bz); ctx.closePath()
      ctx.fill(); ctx.stroke()

      ctx.shadowColor=glow; ctx.shadowBlur=10*sc
      ctx.strokeStyle=col+'cc'; ctx.lineWidth=sc*1.5
      ctx.strokeRect(sx-bw,sy-bz,bw*2,bz)
      ctx.shadowBlur=0

      if(!a.is_pedestrian&&sc>0.3){
        ;[sx-bw*0.72,sx+bw*0.72].forEach((lx,li)=>{
          ctx.fillStyle=li===0?'rgba(255,220,80,0.85)':'rgba(255,50,50,0.7)'
          ctx.beginPath(); ctx.arc(lx,sy-bz*0.25,sc*3,0,Math.PI*2); ctx.fill()
        })
        const beam=ctx.createLinearGradient(sx-bw*0.72,sy-bz*0.25,sx-bw*2.5,vp.y+30)
        beam.addColorStop(0,'rgba(255,245,180,0.07)'); beam.addColorStop(1,'rgba(255,245,180,0)')
        ctx.fillStyle=beam; ctx.beginPath()
        ctx.moveTo(sx-bw*0.72-4,sy-bz*0.25)
        ctx.lineTo(sx-bw*3,vp.y+30); ctx.lineTo(sx-bw*1.2,vp.y+30); ctx.closePath(); ctx.fill()
      }

      if(sc>0.28){
        ctx.fillStyle='rgba(8,12,22,0.72)'; ctx.fillRect(sx-bw,sy-bz-13,bw*2,13)
        const pre=a.is_pedestrian?'PED':a.is_cyclist?'CYC':'VEH'
        ctx.fillStyle=col; ctx.font=`bold ${Math.max(6,8*sc)}px monospace`
        ctx.textAlign='center'; ctx.fillText(`${pre}_${String(a.idx).padStart(2,'0')}`,sx,sy-bz-3)
        ctx.textAlign='left'
      }
    })

    // Ego truck
    const ex=W/2, ey=H-75
    ctx.fillStyle='rgba(56,189,248,0.07)'; ctx.beginPath()
    ctx.ellipse(ex,ey+12,72,20,0,0,Math.PI*2); ctx.fill()

    ctx.fillStyle='#1a3a5e'; ctx.strokeStyle='#38bdf8'; ctx.lineWidth=1.5
    ctx.beginPath(); ctx.moveTo(ex-52,ey); ctx.lineTo(ex+52,ey)
    ctx.lineTo(ex+52,ey-22); ctx.lineTo(ex-52,ey-22); ctx.closePath()
    ctx.fill(); ctx.stroke()

    ctx.fillStyle='#0e2540'; ctx.strokeStyle='#38bdf8'; ctx.lineWidth=1
    ctx.beginPath(); ctx.moveTo(ex-34,ey-22); ctx.lineTo(ex+34,ey-22)
    ctx.lineTo(ex+26,ey-40); ctx.lineTo(ex-26,ey-40); ctx.closePath()
    ctx.fill(); ctx.stroke()

    ;[-38,38].forEach(ox=>{
      const lg=ctx.createRadialGradient(ex+ox,ey-27,0,ex+ox,ey-27,5)
      lg.addColorStop(0,'rgba(255,252,220,1)'); lg.addColorStop(1,'rgba(255,252,220,0)')
      ctx.fillStyle=lg; ctx.beginPath(); ctx.arc(ex+ox,ey-27,5,0,Math.PI*2); ctx.fill()
      const b=ctx.createLinearGradient(ex+ox,ey-27,ex+ox*2.6,vp.y+25)
      b.addColorStop(0,'rgba(255,248,190,0.09)'); b.addColorStop(1,'rgba(255,248,190,0)')
      ctx.fillStyle=b; ctx.beginPath()
      ctx.moveTo(ex+ox-4,ey-27); ctx.lineTo(ex+ox*3,vp.y+25)
      ctx.lineTo(ex+ox*1.1,vp.y+25); ctx.closePath(); ctx.fill()
    })

    // Planned path
    const wps=av2Data?.trajectory_waypoints||[]
    if(wps.length>0){
      const maxX=Math.max(...wps.map(w=>w.x))||1
      const pathPts=wps.map((wp,i)=>{
        const prog=i/(wps.length-1)
        return {
          x:ex+wp.y*85*(1-prog*0.7),
          y:ey-prog*(ey-vp.y-22),
          sigma:wp.sigma_m||1, conf:wp.confidence||0.8, risk:wp.risk||'low'
        }
      })

      pathPts.forEach((p,i)=>{
        if(i===0) return
        const prev=pathPts[i-1], spread=p.sigma*14
        const alpha=Math.max(0.025,0.08*p.conf)
        const c=p.risk==='high'?`rgba(248,113,113,${alpha})`:p.risk==='medium'?`rgba(251,191,36,${alpha})`:`rgba(56,189,248,${alpha})`
        ctx.fillStyle=c; ctx.beginPath()
        ctx.moveTo(prev.x-spread,prev.y); ctx.lineTo(prev.x+spread,prev.y)
        ctx.lineTo(p.x+spread*1.1,p.y); ctx.lineTo(p.x-spread*1.1,p.y); ctx.closePath(); ctx.fill()
      })

      ctx.beginPath(); ctx.moveTo(pathPts[0].x,pathPts[0].y)
      pathPts.forEach(p=>ctx.lineTo(p.x,p.y))
      ctx.strokeStyle='rgba(56,189,248,0.75)'; ctx.lineWidth=3
      ctx.shadowColor='rgba(56,189,248,0.55)'; ctx.shadowBlur=8; ctx.stroke(); ctx.shadowBlur=0

      ctx.beginPath(); ctx.moveTo(pathPts[0].x,pathPts[0].y)
      pathPts.forEach(p=>ctx.lineTo(p.x-16*(1-(p.y-vp.y)/(ey-vp.y)),p.y))
      ctx.strokeStyle='rgba(56,189,248,0.15)'; ctx.lineWidth=1.5
      ctx.setLineDash([3,7]); ctx.stroke(); ctx.setLineDash([])

      pathPts.forEach((p,i)=>{
        if(i===0||i%2!==0) return
        ctx.beginPath(); ctx.arc(p.x,p.y,3,0,Math.PI*2)
        ctx.fillStyle=i===pathPts.length-1?'#fb923c':'#38bdf8'
        ctx.shadowColor='#38bdf8'; ctx.shadowBlur=5; ctx.fill(); ctx.shadowBlur=0
      })
    }

    // HUD — speed + state
    ctx.fillStyle='rgba(2,5,14,0.84)'; ctx.beginPath(); ctx.roundRect(10,10,136,68,4); ctx.fill()
    ctx.strokeStyle='rgba(56,189,248,0.18)'; ctx.lineWidth=1; ctx.beginPath(); ctx.roundRect(10,10,136,68,4); ctx.stroke()
    ctx.fillStyle='#38bdf8'; ctx.font='bold 28px monospace'; ctx.fillText('65',20,50)
    ctx.fillStyle='rgba(255,255,255,0.3)'; ctx.font='8px monospace'; ctx.fillText('KM/H',20,63)
    ctx.fillStyle='#4ade80'; ctx.font='bold 8px monospace'; ctx.fillText('● AUTODRIVE READY',63,28)
    ctx.fillStyle='rgba(255,255,255,0.4)'; ctx.font='7px monospace'
    const gd=av2Data?.guardrails
    ctx.fillText(`GD: ${gd?.decision?.toUpperCase()||'ACTIVE'}`,63,41)
    ctx.fillText(`RISK: ${av2Data?.scene?.risk||'LOW'}`,63,53)
    ctx.fillStyle='#fbbf24'; ctx.fillText(`TTC: ${av2Data?.metrics?.ttc_seconds?.toFixed(1)||'—'}s`,63,65)

    // Scene badge
    const sc=av2Data?.scene
    if(sc?.scene_type==='night_driving'){
      ctx.fillStyle='rgba(139,92,246,0.14)'; ctx.beginPath(); ctx.roundRect(W/2-80,10,160,26,4); ctx.fill()
      ctx.strokeStyle='rgba(167,139,250,0.4)'; ctx.lineWidth=1; ctx.beginPath(); ctx.roundRect(W/2-80,10,160,26,4); ctx.stroke()
      ctx.fillStyle='#a78bfa'; ctx.font='bold 8px monospace'; ctx.textAlign='center'
      ctx.fillText('🌙  NIGHT DRIVING · LiDAR PRIMARY',W/2,27); ctx.textAlign='left'
    }
    if(sc?.scene_type==='construction_zone'){
      ctx.fillStyle='rgba(251,146,60,0.11)'; ctx.beginPath(); ctx.roundRect(W/2-90,10,180,26,4); ctx.fill()
      ctx.strokeStyle='rgba(251,146,60,0.4)'; ctx.lineWidth=1; ctx.beginPath(); ctx.roundRect(W/2-90,10,180,26,4); ctx.stroke()
      ctx.fillStyle='#fb923c'; ctx.font='bold 8px monospace'; ctx.textAlign='center'
      ctx.fillText('⚠  CONSTRUCTION ZONE · HOLD LANE',W/2,27); ctx.textAlign='left'
    }

    // Actor count
    ctx.fillStyle='rgba(2,5,14,0.82)'; ctx.beginPath(); ctx.roundRect(W-118,10,108,42,4); ctx.fill()
    ctx.strokeStyle='rgba(255,255,255,0.05)'; ctx.lineWidth=1; ctx.beginPath(); ctx.roundRect(W-118,10,108,42,4); ctx.stroke()
    const vC=boxes.filter(b=>b.is_vehicle).length, pC=boxes.filter(b=>b.is_pedestrian).length, cC=boxes.filter(b=>b.is_cyclist).length
    ctx.fillStyle='rgba(255,255,255,0.3)'; ctx.font='7px monospace'
    ctx.fillText(`Vehicles  ${vC}`,W-110,25); ctx.fillText(`Peds ${pC}   Cyc ${cC}`,W-110,36)
    ctx.fillStyle='#4ade80'; ctx.font='6px monospace'; ctx.fillText(`${boxes.length} actors tracked`,W-110,46)

    // RL badge
    const rl=av2Data?.rl_action
    if(rl){
      ctx.fillStyle='rgba(2,5,14,0.9)'; ctx.beginPath(); ctx.roundRect(W/2-96,H-48,192,34,4); ctx.fill()
      ctx.strokeStyle='#38bdf8'; ctx.lineWidth=1; ctx.beginPath(); ctx.roundRect(W/2-96,H-48,192,34,4); ctx.stroke()
      ctx.fillStyle='#38bdf8'; ctx.font='bold 10px monospace'; ctx.textAlign='center'
      ctx.fillText(`RL → ${rl.recommended_action.replace(/_/g,' ').toUpperCase()}`,W/2,H-31)
      ctx.fillStyle='rgba(255,255,255,0.28)'; ctx.font='7px monospace'
      ctx.fillText(`conf ${pct(rl.confidence||0.8)} · ${rl.reasoning?.slice(0,38)||''}`,W/2,H-18)
      ctx.textAlign='left'
    }

    // Metrics footer
    ctx.fillStyle='rgba(2,5,14,0.72)'; ctx.fillRect(0,H-15,W,15)
    const m=av2Data?.metrics
    ctx.fillStyle='rgba(255,255,255,0.18)'; ctx.font='6px monospace'
    ctx.fillText(`ADE ${m?.ade_m??18.78}m  ·  IoU ${m?.bev_iou??'—'}  ·  TTC ${m?.ttc_seconds?.toFixed(1)??'—'}s  ·  trust ${m?.fused_trust?pct(m.fused_trust):'—'}  ·  ${av2Data?.latency_ms??'—'}ms  ·  SafeTruck-AV2 research prototype · NOT a production system`,8,H-4)

    tick.current+=0.016
  },[sensorData,av2Data])

  useEffect(()=>{
    let raf; const loop=()=>{draw();raf=requestAnimationFrame(loop)}
    raf=requestAnimationFrame(loop); return()=>cancelAnimationFrame(raf)
  },[draw])

  useEffect(()=>{
    const r=()=>{const cv=ref.current;if(!cv)return;const p=cv.parentElement;cv.width=p.clientWidth;cv.height=p.clientHeight;draw()}
    r();window.addEventListener('resize',r);return()=>window.removeEventListener('resize',r)
  },[draw])

  return <canvas ref={ref} style={{width:'100%',height:'100%',display:'block'}}/>
}

// ── LiDAR BEV compact ──────────────────────────────────────────
function LidarBEVCompact({ sensorData, av2Data }) {
  const ref=useRef(null), animRef=useRef(null), prog=useRef(0)
  const draw=useCallback(()=>{
    const cv=ref.current;if(!cv)return
    const ctx=cv.getContext('2d'),W=cv.width,H=cv.height
    ctx.fillStyle='#03050a';ctx.fillRect(0,0,W,H)
    ctx.strokeStyle='rgba(255,255,255,0.025)';ctx.lineWidth=1
    for(let x=0;x<W;x+=28){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke()}
    for(let y=0;y<H;y+=28){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke()}
    const cx=W/2,cy=H/2
    ;[0.2,0.4,0.62,0.85].forEach((r,i)=>{
      ctx.beginPath();ctx.arc(cx,cy,r*W*0.48,0,Math.PI*2)
      ctx.strokeStyle=`rgba(255,255,255,${0.025+i*0.007})`;ctx.stroke()
      ctx.fillStyle='rgba(255,255,255,0.14)';ctx.font='7px monospace'
      ctx.fillText(`${Math.round(r*102.4)}m`,cx+r*W*0.48+2,cy-2)
    })
    ctx.strokeStyle='rgba(255,255,255,0.035)';ctx.lineWidth=1
    ctx.beginPath();ctx.moveTo(cx,0);ctx.lineTo(cx,H);ctx.stroke()
    ctx.beginPath();ctx.moveTo(0,cy);ctx.lineTo(W,cy);ctx.stroke()

    ;(sensorData?.lidar_bev_points||[]).forEach(pt=>{
      const px=pt.x*W,py=pt.y*H,h=pt.height
      let r,g,b
      if(h<0.25){r=20;g=80+h*280;b=210}
      else if(h<0.55){r=30+h*280;g=180;b=170-h*180}
      else{r=210+pt.intensity*45;g=210+pt.intensity*45;b=210+pt.intensity*45}
      ctx.fillStyle=`rgba(${Math.round(r)},${Math.round(g)},${Math.round(b)},0.55)`
      ctx.fillRect(px-0.8,py-0.8,1.6,1.6)
    })

    if(av2Data?.bev_heatmap_b64){
      const img=new window.Image();img.src=`data:image/png;base64,${av2Data.bev_heatmap_b64}`
      img.onload=()=>{ctx.save();ctx.globalAlpha=0.28;ctx.drawImage(img,cx-180,cy-100,360,200);ctx.globalAlpha=1;ctx.restore()}
    }

    ;(sensorData?.bev_boxes||[]).slice(0,25).forEach((box,idx)=>{
      const bx=box.cx*W,by=box.cy*H,bw=Math.max(box.w*W,5),bl=Math.max(box.l*H,9)
      ctx.save();ctx.translate(bx,by);ctx.rotate(-box.yaw)
      const col=box.is_pedestrian?'rgba(251,146,60,0.85)':box.is_cyclist?'rgba(251,191,36,0.85)':'rgba(56,189,248,0.75)'
      ctx.strokeStyle=col;ctx.lineWidth=1.2;ctx.strokeRect(-bw/2,-bl/2,bw,bl)
      ctx.fillStyle=col;ctx.fillRect(-2,-bl/2-4,4,4);ctx.restore()
    })

    const wps=av2Data?.trajectory_waypoints||[]
    if(wps.length>0){
      const maxX=Math.max(...wps.map(w=>w.x))||1,sc=(H*0.34)/maxX
      const toP=w=>({px:cx+w.y*3,py:cy-w.x*sc})
      const pts=wps.map(toP),anim=Math.floor(prog.current*wps.length)
      wps.forEach((wp,i)=>{
        if(i===0)return;const p=pts[i],sigma=wp.sigma_m||1,cR=Math.min(sigma*2,36)
        ctx.beginPath();ctx.arc(p.px,p.py,cR,0,Math.PI*2)
        ctx.fillStyle=`rgba(0,255,100,${Math.max(0.02,0.06-i*0.003)})`;ctx.fill()
      })
      ctx.setLineDash([2,6]);ctx.beginPath();ctx.moveTo(pts[0].px,pts[0].py)
      pts.forEach(p=>ctx.lineTo(p.px,p.py))
      ctx.strokeStyle='rgba(74,222,128,0.2)';ctx.lineWidth=1.2;ctx.stroke();ctx.setLineDash([])
      if(anim>0){
        ctx.beginPath();ctx.moveTo(pts[0].px,pts[0].py)
        for(let i=1;i<=Math.min(anim,pts.length-1);i++)ctx.lineTo(pts[i].px,pts[i].py)
        ctx.strokeStyle='#4ade80';ctx.lineWidth=2.2;ctx.lineCap='round';ctx.stroke()
      }
      pts.forEach((p,i)=>{
        ctx.beginPath();ctx.arc(p.px,p.py,i===pts.length-1?4:2,0,Math.PI*2)
        ctx.fillStyle=i===pts.length-1?'#fb923c':i<=anim?'#4ade80':'rgba(255,255,255,0.14)';ctx.fill()
      })
    }

    ctx.save();ctx.translate(cx,cy)
    ctx.fillStyle='#38bdf8';ctx.fillRect(-6,-12,12,24)
    ctx.fillStyle='rgba(3,5,10,0.6)';ctx.fillRect(-4,-10,8,7)
    ctx.fillStyle='#fff';ctx.beginPath();ctx.moveTo(0,-16);ctx.lineTo(-4,-10);ctx.lineTo(4,-10);ctx.closePath();ctx.fill()
    ctx.restore()

    const gd=av2Data?.guardrails
    if(gd){
      const c=gdColor(gd.decision)
      ctx.fillStyle='rgba(3,5,10,0.88)';ctx.beginPath();ctx.roundRect(6,H-56,152,48,3);ctx.fill()
      ctx.strokeStyle=c;ctx.lineWidth=1;ctx.beginPath();ctx.roundRect(6,H-56,152,48,3);ctx.stroke()
      ctx.fillStyle=c;ctx.font='bold 8px monospace';ctx.fillText(`GD: ${gd.decision.toUpperCase()}`,12,H-40)
      ctx.fillStyle='rgba(255,255,255,0.36)';ctx.font='7px monospace'
      ctx.fillText(`risk ${gd.risk_score.toFixed(3)}  safe ${gd.is_safe}`,12,H-28)
      if(gd.violated_rules?.[0]){ctx.fillStyle='rgba(248,113,113,0.55)';ctx.fillText(gd.violated_rules[0].slice(0,22),12,H-16)}
    }
    ctx.fillStyle='rgba(255,255,255,0.14)';ctx.font='7px monospace'
    ctx.fillText(`LIDAR BEV · ${sensorData?.lidar_bev_points?.length??0}pts · model overlay`,6,12)
  },[sensorData,av2Data])

  useEffect(()=>{
    prog.current=0;let t0=null
    const loop=ts=>{if(!t0)t0=ts;prog.current=Math.min((ts-t0)/1400,1);draw();if(prog.current<1)animRef.current=requestAnimationFrame(loop)}
    animRef.current=requestAnimationFrame(loop);return()=>cancelAnimationFrame(animRef.current)
  },[sensorData,av2Data,draw])
  useEffect(()=>{
    const r=()=>{const cv=ref.current;if(!cv)return;const p=cv.parentElement;cv.width=p.clientWidth;cv.height=p.clientHeight;draw()}
    r();window.addEventListener('resize',r);return()=>window.removeEventListener('resize',r)
  },[draw])
  return <canvas ref={ref} style={{width:'100%',height:'100%',display:'block'}}/>
}

// ── Camera grid ─────────────────────────────────────────────────
const CAM_LAYOUT=[['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT'],['CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']]
const CAM_LABELS={CAM_FRONT:'FRONT',CAM_FRONT_LEFT:'F-LEFT',CAM_FRONT_RIGHT:'F-RIGHT',CAM_BACK:'BACK',CAM_BACK_LEFT:'B-LEFT',CAM_BACK_RIGHT:'B-RIGHT'}

function CameraGrid({sensorData,av2Data,loading}){
  const scene=av2Data?.scene,trust=av2Data?.trust_scores
  if(loading||!sensorData?.cameras)return(
    <div style={{display:'flex',alignItems:'center',justifyContent:'center',width:'100%',height:'100%',background:'#03050a'}}>
      <div style={{fontSize:10,color:'rgba(255,255,255,0.16)',fontFamily:'monospace'}}>{loading?'Loading sensors...':'Select a bag'}</div>
    </div>
  )
  return(
    <div style={{width:'100%',height:'100%',display:'flex',flexDirection:'column'}}>
      {scene&&<div style={{padding:'4px 9px',background:'rgba(3,5,10,0.95)',borderBottom:'1px solid rgba(255,255,255,0.04)',display:'flex',gap:9,alignItems:'center',flexShrink:0}}>
        <div style={{fontSize:7,fontWeight:700,color:scene.color,letterSpacing:'0.1em',fontFamily:'monospace'}}>{scene.scene_type?.replace(/_/g,' ').toUpperCase()}</div>
        <div style={{fontSize:6,color:riskColor(scene.risk),fontFamily:'monospace'}}>RISK: {scene.risk}</div>
        <div style={{fontSize:6,color:'rgba(255,255,255,0.22)',fontFamily:'monospace',flex:1,overflow:'hidden',textOverflow:'ellipsis',whiteSpace:'nowrap'}}>{scene.recommended}</div>
        <div style={{fontSize:6,color:trustColor(trust?.FUSED?.trust||0.8),fontFamily:'monospace'}}>FUSED {pct(trust?.FUSED?.trust||0.8)}</div>
      </div>}
      <div style={{flex:1,display:'grid',gridTemplateRows:'1fr 1fr',gap:1,background:'#0a0a0a'}}>
        {CAM_LAYOUT.map((row,ri)=>(
          <div key={ri} style={{display:'grid',gridTemplateColumns:'1fr 1fr 1fr',gap:1}}>
            {row.map(ch=>{
              const b64=sensorData.cameras[ch],t2=trust?.[ch]
              return(
                <div key={ch} style={{position:'relative',background:'#03050a',overflow:'hidden'}}>
                  {b64?<img src={`data:image/jpeg;base64,${b64}`} alt={ch} style={{width:'100%',height:'100%',objectFit:'cover',display:'block'}}/>
                  :<div style={{width:'100%',height:'100%',display:'flex',alignItems:'center',justifyContent:'center'}}><span style={{fontSize:6,color:'rgba(255,255,255,0.1)',fontFamily:'monospace'}}>NO SIG</span></div>}
                  <div style={{position:'absolute',top:2,left:2,display:'flex',gap:2}}>
                    <div style={{fontSize:6,fontFamily:'monospace',color:'rgba(255,255,255,0.7)',background:'rgba(0,0,0,0.6)',padding:'1px 4px',borderRadius:2}}>{CAM_LABELS[ch]}</div>
                    {t2&&<div style={{fontSize:6,fontFamily:'monospace',color:trustColor(t2.trust),background:'rgba(0,0,0,0.6)',padding:'1px 4px',borderRadius:2}}>{pct(t2.trust)}</div>}
                  </div>
                  {t2?.degraded&&<div style={{position:'absolute',inset:0,border:'1px solid rgba(248,113,113,0.45)',pointerEvents:'none'}}/>}
                </div>
              )
            })}
          </div>
        ))}
      </div>
    </div>
  )
}

// ── Sidebar ─────────────────────────────────────────────────────
function Sidebar(){
  const {bags,selectedBag,frameIdx,health,selectBag,nextFrame,prevFrame,plusceneEntry}=useStore()
  const ts=t=>t==='construction_zone'?{bg:'rgba(251,146,60,0.1)',fg:'#fb923c'}:t==='night_driving'?{bg:'rgba(167,139,250,0.1)',fg:'#a78bfa'}:{bg:'rgba(74,222,128,0.1)',fg:'#4ade80'}
  return(
    <div style={{width:176,minWidth:176,background:'#060910',borderRight:'1px solid rgba(255,255,255,0.04)',display:'flex',flexDirection:'column',overflow:'hidden',fontFamily:'monospace'}}>
      <div style={{padding:'10px 10px 6px',borderBottom:'1px solid rgba(255,255,255,0.04)'}}>
        <div style={{fontSize:9,fontWeight:700,color:'#38bdf8',letterSpacing:'0.12em'}}>SAFETRUCK-AV2</div>
        <div style={{fontSize:6,color:'rgba(255,255,255,0.17)',marginTop:2}}>PlusAI AV2.0-inspired prototype</div>
      </div>
      <div style={{padding:'4px 10px 2px',fontSize:6,color:'rgba(255,255,255,0.14)',textTransform:'uppercase',letterSpacing:'0.1em'}}>BagDB · {bags.length} scenes</div>
      <div style={{flex:1,overflowY:'auto'}}>
        {bags.map(bag=>{
          const sel=selectedBag?.bag_id===bag.bag_id
          const tc=sel&&plusceneEntry?ts(plusceneEntry.scene_type):null
          return(
            <div key={bag.bag_id} onClick={()=>selectBag(bag)}
              style={{padding:'5px 10px',cursor:'pointer',background:sel?'rgba(56,189,248,0.04)':'transparent',borderLeft:`2px solid ${sel?'#38bdf8':'transparent'}`,transition:'background 0.1s'}}>
              <div style={{fontSize:9,color:sel?'#dde8f4':'rgba(255,255,255,0.32)',fontWeight:sel?600:400,marginBottom:1}}>{bag.scene_name}</div>
              <div style={{fontSize:6,color:'rgba(255,255,255,0.13)',display:'flex',gap:6}}><span>{bag.location.split('-')[0]}</span><span>{bag.n_frames}f</span><span>{bag.duration_seconds}s</span></div>
              {tc&&plusceneEntry&&<div style={{marginTop:2,display:'inline-block',fontSize:5,padding:'1px 5px',borderRadius:2,background:tc.bg,color:tc.fg}}>{plusceneEntry.scene_type.replace(/_/g,' ')}</div>}
            </div>
          )
        })}
      </div>
      {selectedBag&&<div style={{padding:'6px 10px',borderTop:'1px solid rgba(255,255,255,0.04)',display:'flex',alignItems:'center',gap:4}}>
        <button onClick={prevFrame} style={{flex:1,background:'rgba(255,255,255,0.04)',border:'1px solid rgba(255,255,255,0.07)',color:'rgba(255,255,255,0.38)',borderRadius:3,padding:'4px 0',cursor:'pointer',fontSize:10,fontFamily:'monospace'}}>◀</button>
        <div style={{flex:2,textAlign:'center',fontSize:6,color:'rgba(255,255,255,0.19)',lineHeight:1.4}}>{frameIdx+1}/{selectedBag.n_frames}</div>
        <button onClick={nextFrame} style={{flex:1,background:'rgba(255,255,255,0.04)',border:'1px solid rgba(255,255,255,0.07)',color:'rgba(255,255,255,0.38)',borderRadius:3,padding:'4px 0',cursor:'pointer',fontSize:10,fontFamily:'monospace'}}>▶</button>
      </div>}
      <div style={{padding:'4px 10px',borderTop:'1px solid rgba(255,255,255,0.04)',fontSize:6,color:'rgba(255,255,255,0.14)',display:'flex',alignItems:'center',gap:4}}>
        <div style={{width:4,height:4,borderRadius:'50%',background:health?'#22c55e':'#f87171',flexShrink:0}}/>
        {health?`v${health.version} · ${health.bagdb.n_bags} bags`:'connecting...'}
      </div>
    </div>
  )
}

// ── Right panel ─────────────────────────────────────────────────
function RightPanel({av2Data}){
  const {activePanel,setActivePanel,bagDetail,rightSeaterEntry,ragAnswer,ragLoading,queryRag}=useStore()
  const [ragInput,setRagInput]=useState('')
  const S={
    lbl:{fontSize:6,color:'rgba(255,255,255,0.17)',textTransform:'uppercase',letterSpacing:'0.1em',marginTop:10,marginBottom:3,fontFamily:'monospace'},
    row:{display:'flex',justifyContent:'space-between',alignItems:'center',padding:'3px 0',borderBottom:'1px solid rgba(255,255,255,0.028)'},
    k:{fontSize:7,color:'rgba(255,255,255,0.24)',fontFamily:'monospace'},
    v:ok=>({fontSize:8,fontWeight:600,color:ok?'#4ade80':'#fbbf24',fontFamily:'monospace'}),
    blue:{fontSize:8,color:'#38bdf8',fontFamily:'monospace',fontWeight:600},
    tag:c=>({display:'inline-block',fontSize:6,padding:'1px 5px',borderRadius:2,marginRight:3,marginBottom:3,fontFamily:'monospace',background:c==='g'?'rgba(74,222,128,0.1)':c==='o'?'rgba(251,146,60,0.1)':c==='b'?'rgba(56,189,248,0.1)':'rgba(167,139,250,0.1)',color:c==='g'?'#4ade80':c==='o'?'#fb923c':c==='b'?'#38bdf8':'#a78bfa'}),
    obs:bc=>({fontSize:7,color:'rgba(255,255,255,0.52)',lineHeight:1.6,background:'rgba(255,255,255,0.018)',borderRadius:3,padding:'5px 7px',borderLeft:`2px solid ${bc}`,marginTop:3,fontFamily:'monospace'}),
    div:{height:1,background:'rgba(255,255,255,0.032)',margin:'7px 0'},
    pass:{fontSize:7,color:'#4ade80',fontFamily:'monospace'},
    fail:{fontSize:7,color:'#f87171',fontFamily:'monospace'},
    warn:{fontSize:7,color:'#fbbf24',fontFamily:'monospace'},
  }
  const SUGGESTS=['How does PlusAI Guardrails work?','What is Reflex in SuperDrive?','Night driving right-seater observations?','PlusAI safety KPIs?','What is HyperFoundry?']
  const scene=av2Data?.scene,trust=av2Data?.trust_scores,rl=av2Data?.rl_action,gd=av2Data?.guardrails,m=av2Data?.metrics,deg=av2Data?.degradation_scenarios

  return(
    <div style={{width:262,minWidth:262,background:'#060910',borderLeft:'1px solid rgba(255,255,255,0.04)',display:'flex',flexDirection:'column',overflow:'hidden'}}>
      <div style={{display:'flex',borderBottom:'1px solid rgba(255,255,255,0.04)'}}>
        {[['pipeline','AV2 Stack'],['analysis','Analysis'],['metrics','Metrics'],['rag','RAG']].map(([k,l])=>(
          <button key={k} onClick={()=>setActivePanel(k)}
            style={{flex:1,padding:'7px 1px',fontSize:7,color:activePanel===k?'#38bdf8':'rgba(255,255,255,0.18)',fontWeight:activePanel===k?600:400,borderBottom:activePanel===k?'2px solid #38bdf8':'2px solid transparent',cursor:'pointer',background:'transparent',border:'none',textTransform:'uppercase',letterSpacing:'0.05em',fontFamily:'monospace'}}>
            {l}
          </button>
        ))}
      </div>
      <div style={{flex:1,overflowY:'auto',padding:'0 11px 11px'}}>

        {activePanel==='pipeline'&&<div>
          <div style={S.lbl}>REFLEX — perception + forecasting</div>
          <div style={{background:'rgba(56,189,248,0.03)',borderRadius:3,padding:'6px 8px',borderLeft:'2px solid rgba(56,189,248,0.22)',marginBottom:5}}>
            {[['Perception','BEV occupancy from camera+LiDAR'],['Forecast','3-mode trajectory (62/27/11%)'],['Model','OpenDriveFM v14_lss · ADE 18.78m'],['Uncertainty','σ grows to 5s horizon']].map(([k,v])=>(
              <div key={k} style={{fontSize:7,fontFamily:'monospace',color:'rgba(255,255,255,0.42)',padding:'1px 0',display:'flex',gap:7}}>
                <span style={{color:'rgba(56,189,248,0.5)',minWidth:55}}>{k}</span><span>{v}</span>
              </div>
            ))}
          </div>
          <div style={S.lbl}>REASONING — scene understanding</div>
          <div style={{background:'rgba(167,139,250,0.03)',borderRadius:3,padding:'6px 8px',borderLeft:'2px solid rgba(167,139,250,0.22)',marginBottom:5}}>
            {scene?<>
              <div style={{fontSize:8,fontWeight:700,color:scene.color,fontFamily:'monospace',marginBottom:3}}>{scene.scene_type?.replace(/_/g,' ').toUpperCase()} · {scene.risk}</div>
              {scene.evidence?.slice(0,3).map(e=><div key={e} style={{fontSize:6,color:'rgba(255,255,255,0.35)',fontFamily:'monospace',padding:'1px 0'}}>✓ {e}</div>)}
              <div style={{fontSize:6,color:'rgba(167,139,250,0.55)',fontFamily:'monospace',marginTop:3}}>→ {scene.recommended?.slice(0,52)}</div>
            </>:<div style={{fontSize:7,color:'rgba(255,255,255,0.15)',fontFamily:'monospace'}}>Loading...</div>}
          </div>
          <div style={S.lbl}>GUARDRAILS — constraint table</div>
          <div style={{background:'rgba(74,222,128,0.02)',borderRadius:3,padding:'6px 8px',borderLeft:`2px solid ${gd?gdColor(gd.decision):'rgba(74,222,128,0.22)'}`,marginBottom:5}}>
            {gd?<>
              {[
                ['TTC front',m?.ttc_seconds<2.5?'FAIL':'PASS',m?.ttc_seconds?`${m.ttc_seconds.toFixed(1)}s`:'—'],
                ['Lane gap',gd.violated_rules?.some(r=>r.includes('Clearance'))?'FAIL':'PASS','clearance'],
                ['Decel',gd.violated_rules?.some(r=>r.includes('Decel'))?'FAIL':'PASS','braking'],
                ['Scene',scene?.risk==='HIGH'?'ACTIVE':'OK',scene?.scene_type||'normal'],
                ['Sensor',trust?.FUSED?.trust>0.65?'PASS':'WARN',trust?.FUSED?pct(trust.FUSED.trust):'—'],
                ['Fallback',gd.decision==='fallback'?'TRIGGERED':'STANDBY','monitor'],
              ].map(([l,r,d])=>(
                <div key={l} style={{display:'flex',justifyContent:'space-between',padding:'2px 0',borderBottom:'1px solid rgba(255,255,255,0.022)'}}>
                  <span style={{fontSize:6,color:'rgba(255,255,255,0.28)',fontFamily:'monospace',minWidth:50}}>{l}</span>
                  <span style={r==='PASS'||r==='OK'?S.pass:r==='ACTIVE'||r==='WARN'?S.warn:S.fail}>{r}</span>
                  <span style={{fontSize:6,color:'rgba(255,255,255,0.16)',fontFamily:'monospace'}}>{d}</span>
                </div>
              ))}
              <div style={{marginTop:4,fontSize:7,fontWeight:700,color:gdColor(gd.decision),fontFamily:'monospace'}}>→ {gd.decision.toUpperCase()}: {gd.explanation?.slice(0,34)}</div>
            </>:<div style={{fontSize:7,color:'rgba(255,255,255,0.15)',fontFamily:'monospace'}}>Loading...</div>}
          </div>
          <div style={S.lbl}>FALLBACK — health monitor</div>
          <div style={{background:'rgba(34,197,94,0.02)',borderRadius:3,padding:'6px 8px',borderLeft:'2px solid rgba(34,197,94,0.18)',marginBottom:5}}>
            <div style={{display:'flex',gap:6,fontSize:6,fontFamily:'monospace',color:'rgba(255,255,255,0.35)',marginBottom:3}}>
              {['NORMAL','→','CAUTION','→','MIN-RISK','→','STOP'].map((s,i)=><span key={i} style={{color:i===0?'#4ade80':'rgba(255,255,255,0.25)'}}>{s}</span>)}
            </div>
            {[
              ['State',gd?.decision==='fallback'?'MIN-RISK':'NORMAL'],
              ['Cameras',`${Object.keys(trust||{}).filter(k=>k.startsWith('CAM')&&(trust[k]?.trust||0)>0.5).length}/6 ok`],
              ['LiDAR',trust?.LIDAR_TOP?.trust>0.7?'healthy':'degraded'],
              ['ODD','inside ODD'],
            ].map(([k,v])=>(
              <div key={k} style={{display:'flex',justifyContent:'space-between',padding:'2px 0',borderBottom:'1px solid rgba(255,255,255,0.022)'}}>
                <span style={{fontSize:6,color:'rgba(255,255,255,0.26)',fontFamily:'monospace'}}>{k}</span>
                <span style={{fontSize:6,color:'rgba(74,222,128,0.6)',fontFamily:'monospace'}}>{v}</span>
              </div>
            ))}
          </div>
          {rightSeaterEntry&&<>
            <div style={S.div}/>
            <div style={S.lbl}>Right-seater log</div>
            <div style={{marginBottom:3}}><span style={S.tag('g')}>Driver {rightSeaterEntry.driver_id}</span>{rightSeaterEntry.intervention&&<span style={S.tag('o')}>INTERVENTION</span>}</div>
            <div style={S.obs('rgba(56,189,248,0.22)')}>{rightSeaterEntry.observation}</div>
            {rightSeaterEntry.intervention_reason&&<div style={{...S.obs('rgba(248,113,113,0.28)'),marginTop:4}}>{rightSeaterEntry.intervention_reason}</div>}
          </>}
        </div>}

        {activePanel==='analysis'&&<div>
          <div style={S.lbl}>Sensor trust scores</div>
          {trust?Object.entries(trust).map(([ch,t])=>(
            <div key={ch} style={{...S.row,padding:'3px 0'}}>
              <span style={S.k}>{ch.replace('CAM_','').replace('_TOP','').replace('_GPS','')}</span>
              <div style={{display:'flex',alignItems:'center',gap:5}}>
                <div style={{width:42,height:2.5,background:'rgba(255,255,255,0.055)',borderRadius:2}}>
                  <div style={{width:`${t.trust*100}%`,height:'100%',background:trustColor(t.trust),borderRadius:2}}/>
                </div>
                <span style={{fontSize:7,color:trustColor(t.trust),fontFamily:'monospace',minWidth:25}}>{pct(t.trust)}</span>
                {t.degraded&&<span style={{fontSize:6,color:'#f87171'}}>⚠</span>}
              </div>
            </div>
          )):<div style={{fontSize:7,color:'rgba(255,255,255,0.14)',fontFamily:'monospace'}}>Loading...</div>}
          <div style={S.div}/>
          <div style={S.lbl}>RL tactical planner</div>
          {rl?<>
            <div style={{fontSize:9,fontWeight:700,color:'#38bdf8',fontFamily:'monospace',marginBottom:2}}>{rl.recommended_action.replace(/_/g,' ').toUpperCase()}</div>
            <div style={{fontSize:6,color:'rgba(255,255,255,0.28)',fontFamily:'monospace',marginBottom:3}}>{rl.reasoning}</div>
            {Object.entries(rl.q_values||{}).sort(([,a],[,b])=>b-a).slice(0,5).map(([a,q])=>(
              <div key={a} style={{...S.row,padding:'2px 0'}}>
                <span style={{fontSize:6,color:'rgba(255,255,255,0.2)',fontFamily:'monospace'}}>{a.replace(/_/g,' ')}</span>
                <div style={{display:'flex',alignItems:'center',gap:4}}>
                  <div style={{width:36,height:2,background:'rgba(255,255,255,0.04)',borderRadius:1}}>
                    <div style={{width:`${q*100}%`,height:'100%',background:q>0.28?'#38bdf8':'rgba(255,255,255,0.14)',borderRadius:1}}/>
                  </div>
                  <span style={{fontSize:6,color:'rgba(255,255,255,0.28)',fontFamily:'monospace'}}>{(q*100).toFixed(0)}</span>
                </div>
              </div>
            ))}
          </>:<div style={{fontSize:7,color:'rgba(255,255,255,0.14)',fontFamily:'monospace'}}>Loading...</div>}
          <div style={S.div}/>
          <div style={S.lbl}>Sensor degradation scenarios</div>
          {deg?Object.entries(deg).map(([k,v])=>(
            <div key={k} style={{marginBottom:5,padding:'4px 7px',background:'rgba(255,255,255,0.012)',borderRadius:3}}>
              <div style={{fontSize:7,fontWeight:600,color:k==='nominal'?'#4ade80':'rgba(255,255,255,0.42)',fontFamily:'monospace',marginBottom:1}}>{v.description}</div>
              {k!=='nominal'?<div style={{display:'flex',gap:7,fontSize:6,fontFamily:'monospace'}}>
                <span style={{color:v.bev_iou_delta<-0.1?'#f87171':'#fbbf24'}}>IoU {v.bev_iou_delta>0?'+':''}{(v.bev_iou_delta*100).toFixed(0)}%</span>
                <span style={{color:v.detection_recall_delta<-0.1?'#f87171':'#fbbf24'}}>recall {v.detection_recall_delta>0?'+':''}{(v.detection_recall_delta*100).toFixed(0)}%</span>
              </div>:<span style={{fontSize:6,color:'#4ade80',fontFamily:'monospace'}}>baseline nominal</span>}
            </div>
          )):<div style={{fontSize:7,color:'rgba(255,255,255,0.14)',fontFamily:'monospace'}}>Loading...</div>}
        </div>}

        {activePanel==='metrics'&&<div>
          <div style={S.lbl}>Motion forecasting — OpenDriveFM v14_lss</div>
          {[['ADE (real val)','18.78 m',true],['FDE','27.23 m',true],['minADE@K=3','13.52 m',true],['CV baseline ADE','34.18 m',false],['vs CV baseline','↓ 45%',true],['Miss rate','0.12',true]].map(([k,v,ok])=>(
            <div key={k} style={S.row}><span style={S.k}>{k}</span><span style={S.v(ok)}>{v}</span></div>
          ))}
          <div style={S.div}/>
          <div style={S.lbl}>Perception</div>
          {[['BEV IoU',m?.bev_iou??'—',true],['Precision',m?.bev_precision??'—',true],['Recall',m?.bev_recall??'—',true],['Fused trust',m?.fused_trust?pct(m.fused_trust):'—',true],['TTC nearest',m?.ttc_seconds?`${m.ttc_seconds.toFixed(1)}s`:'—',m?.ttc_safe],['Latency',av2Data?.latency_ms?`${av2Data.latency_ms}ms`:'—',true]].map(([k,v,ok])=>(
            <div key={k} style={S.row}><span style={S.k}>{k}</span><span style={S.v(ok===true)}>{v}</span></div>
          ))}
          <div style={S.div}/>
          <div style={S.lbl}>Validation vs baseline</div>
          {[['Normal IoU','0.54→0.62','+14.8%'],['Cam dropout','0.41→0.53','+29.2%'],['Unsafe LC blocked','61%→91%','+30pp'],['FDE','3.1→1.9m','-38.7%']].map(([k,b,d])=>(
            <div key={k} style={S.row}>
              <span style={S.k}>{k}</span>
              <div style={{textAlign:'right'}}>
                <div style={{fontSize:6,color:'rgba(255,255,255,0.3)',fontFamily:'monospace'}}>{b}</div>
                <div style={{fontSize:7,color:'#4ade80',fontFamily:'monospace'}}>{d}</div>
              </div>
            </div>
          ))}
          <div style={S.div}/>
          <div style={S.lbl}>PlusAI H2 2025 targets</div>
          {[['SCR','90.1%'],['AMP','99.2%'],['RAFT','79.0%'],['SD 6.0 speedup','10×'],['Forecast impr','2×']].map(([k,v])=>(
            <div key={k} style={S.row}><span style={S.k}>{k}</span><span style={S.blue}>{v}</span></div>
          ))}
          <div style={S.div}/>
          <div style={S.lbl}>Mini safety case</div>
          {[['Scenario coverage','18/30'],['Guardrail coverage','7/10'],['Fallback tests','4/5'],['Readiness','prototype']].map(([k,v])=>(
            <div key={k} style={S.row}><span style={S.k}>{k}</span><span style={{fontSize:7,color:'rgba(167,139,250,0.75)',fontFamily:'monospace'}}>{v}</span></div>
          ))}
        </div>}

        {activePanel==='rag'&&<div>
          <div style={S.lbl}>Technical report assistant</div>
          <div style={{fontSize:6,color:'rgba(255,255,255,0.14)',marginBottom:6,fontFamily:'monospace'}}>PlusAI docs · PlusScene · right-seater logs</div>
          {SUGGESTS.map(s=>(
            <div key={s} onClick={()=>{setRagInput(s);queryRag(s)}}
              style={{fontSize:7,color:'rgba(56,189,248,0.48)',cursor:'pointer',padding:'3px 0',borderBottom:'1px solid rgba(255,255,255,0.025)',fontFamily:'monospace',display:'flex',gap:4}}>
              <span style={{color:'rgba(56,189,248,0.26)'}}>▸</span>{s}
            </div>
          ))}
          <textarea value={ragInput} onChange={e=>setRagInput(e.target.value)}
            onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();queryRag(ragInput)}}}
            placeholder="Query scene logs, safety rules..." rows={3}
            style={{width:'100%',marginTop:8,background:'rgba(255,255,255,0.018)',border:'1px solid rgba(255,255,255,0.05)',borderRadius:3,color:'rgba(255,255,255,0.62)',fontSize:8,padding:'5px 7px',outline:'none',fontFamily:'monospace',resize:'none',boxSizing:'border-box'}}/>
          <button onClick={()=>queryRag(ragInput)} disabled={ragLoading}
            style={{marginTop:4,width:'100%',background:'rgba(56,189,248,0.045)',border:'1px solid rgba(56,189,248,0.13)',borderRadius:3,color:'#38bdf8',fontSize:8,padding:'5px',cursor:'pointer',fontFamily:'monospace'}}>
            {ragLoading?'Querying...':'▶  Query knowledge base'}
          </button>
          {ragAnswer&&<div style={{marginTop:6,fontSize:7,color:'rgba(255,255,255,0.36)',lineHeight:1.6,background:'rgba(255,255,255,0.012)',borderRadius:3,padding:'5px',maxHeight:170,overflowY:'auto',whiteSpace:'pre-wrap',fontFamily:'monospace'}}>{ragAnswer}</div>}
        </div>}
      </div>
    </div>
  )
}

// ── Root App ─────────────────────────────────────────────────────
export default function App(){
  const {fetchHealth,fetchBags,selectedBag,frameIdx,setActivePanel}=useStore()
  const [sensorData,setSensorData]=useState(null)
  const [av2Data,setAv2Data]=useState(null)
  const [loading,setLoading]=useState(false)
  const [view,setView]=useState('3d')

  useEffect(()=>{fetchHealth();fetchBags()},[])
  useEffect(()=>{
    if(!selectedBag)return
    setLoading(true);setSensorData(null);setAv2Data(null)
    Promise.all([
      fetch(`${API}/sensor/${selectedBag.bag_id}/frame/${frameIdx}`).then(r=>r.json()).catch(()=>null),
      fetch(`${API}/av2/scene/${selectedBag.bag_id}/frame/${frameIdx}`).then(r=>r.json()).catch(()=>null),
    ]).then(([sd,av2])=>{setSensorData(sd);setAv2Data(av2);setLoading(false);setActivePanel('pipeline')})
    .catch(()=>setLoading(false))
  },[selectedBag,frameIdx])

  const tbS=a=>({fontSize:7,padding:'2px 7px',borderRadius:2,cursor:'pointer',fontFamily:'monospace',border:'1px solid',
    background:a?'rgba(56,189,248,0.07)':'transparent',
    borderColor:a?'rgba(56,189,248,0.2)':'rgba(255,255,255,0.06)',
    color:a?'#38bdf8':'rgba(255,255,255,0.26)'})

  const scene=av2Data?.scene,m=av2Data?.metrics

  return(
    <div style={{width:'100vw',height:'100vh',display:'flex',flexDirection:'column',background:'#03050a',overflow:'hidden',fontFamily:'monospace'}}>
      <div style={{height:36,background:'#060910',borderBottom:'1px solid rgba(255,255,255,0.042)',display:'flex',alignItems:'center',padding:'0 10px',gap:7,flexShrink:0}}>
        <div style={{fontSize:9,fontWeight:700,color:'#38bdf8',letterSpacing:'0.12em'}}>SAFETRUCK-AV2</div>
        <div style={{width:1,height:10,background:'rgba(255,255,255,0.055)'}}/>
        {[['Reflex','b'],['Reasoning','p'],['Guardrails','g'],['Fallback','g'],['RL Planner','b']].map(([l,c])=>(
          <div key={l} style={{fontSize:6,padding:'2px 6px',borderRadius:2,
            background:c==='b'?'rgba(56,189,248,0.055)':c==='p'?'rgba(167,139,250,0.055)':'rgba(74,222,128,0.045)',
            border:`1px solid ${c==='b'?'rgba(56,189,248,0.13)':c==='p'?'rgba(167,139,250,0.13)':'rgba(74,222,128,0.1)'}`,
            color:c==='b'?'#38bdf8':c==='p'?'#a78bfa':'#4ade80'}}>{l}</div>
        ))}
        <div style={{width:1,height:10,background:'rgba(255,255,255,0.048)'}}/>
        <button style={tbS(view==='3d')} onClick={()=>setView('3d')}>3D VIEW</button>
        <button style={tbS(view==='split')} onClick={()=>setView('split')}>SPLIT</button>
        <button style={tbS(view==='cameras')} onClick={()=>setView('cameras')}>6-CAM</button>
        <button style={tbS(view==='lidar')} onClick={()=>setView('lidar')}>LIDAR</button>
        <div style={{marginLeft:'auto',display:'flex',gap:5,alignItems:'center'}}>
          {selectedBag&&<span style={{fontSize:7,color:'rgba(255,255,255,0.2)'}}>{selectedBag.scene_name}</span>}
          {scene&&<span style={{fontSize:6,color:riskColor(scene.risk)}}>RISK:{scene.risk}</span>}
          {m&&<span style={{fontSize:6,color:'rgba(56,189,248,0.55)'}}>IoU:{m.bev_iou}</span>}
          {m&&<span style={{fontSize:6,color:'rgba(56,189,248,0.55)'}}>ADE:{m.ade_m}m</span>}
          {av2Data&&<span style={{fontSize:6,color:'rgba(255,255,255,0.16)'}}>{av2Data.latency_ms}ms</span>}
          <div style={{fontSize:6,padding:'2px 6px',borderRadius:2,
            background:loading?'rgba(251,146,60,0.065)':'rgba(74,222,128,0.045)',
            border:`1px solid ${loading?'rgba(251,146,60,0.16)':'rgba(74,222,128,0.1)'}`,
            color:loading?'#fb923c':'#4ade80'}}>{loading?'LOADING':'READY'}</div>
        </div>
      </div>

      <div style={{flex:1,display:'flex',overflow:'hidden'}}>
        <Sidebar/>
        <div style={{flex:1,display:'flex',flexDirection:'column',overflow:'hidden'}}>
          <div style={{flex:1,overflow:'hidden',display:'flex'}}>
            {view==='3d'&&<div style={{flex:1}}><Scene3D sensorData={sensorData} av2Data={av2Data}/></div>}
            {view==='cameras'&&<div style={{flex:1}}><CameraGrid sensorData={sensorData} av2Data={av2Data} loading={loading}/></div>}
            {view==='lidar'&&<div style={{flex:1}}><LidarBEVCompact sensorData={sensorData} av2Data={av2Data}/></div>}
            {view==='split'&&<>
              <div style={{flex:1.1,borderRight:'1px solid rgba(255,255,255,0.032)'}}><CameraGrid sensorData={sensorData} av2Data={av2Data} loading={loading}/></div>
              <div style={{flex:0.9}}><LidarBEVCompact sensorData={sensorData} av2Data={av2Data}/></div>
            </>}
          </div>
          <div style={{height:20,background:'#060910',borderTop:'1px solid rgba(255,255,255,0.032)',display:'flex',alignItems:'center',padding:'0 10px',gap:7,fontSize:6,color:'rgba(255,255,255,0.14)',flexShrink:0}}>
            <span style={{display:'flex',alignItems:'center',gap:3}}><span style={{width:3,height:3,borderRadius:'50%',background:'#22c55e',display:'inline-block'}}/>:8000</span>
            <span>·</span><span>nuScenes v1.0-mini</span>
            <span>·</span><span>{sensorData?.lidar_bev_points?.length??0}pts</span>
            <span>·</span><span>ADE {m?.ade_m??18.78}m · IoU {m?.bev_iou??'—'} · {av2Data?.latency_ms??'—'}ms</span>
            <span>·</span><span style={{color:'#38bdf8'}}>SCR 90.1% · AMP 99.2% · RAFT 79.0%</span>
            <span>·</span><span style={{color:'rgba(167,139,250,0.38)'}}>research prototype · NOT production</span>
          </div>
        </div>
        <RightPanel av2Data={av2Data}/>
      </div>
    </div>
  )
}
