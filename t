[1mdiff --git a/.gitignore b/.gitignore[m
[1mindex 8327f0d..6d3c8c2 100644[m
[1m--- a/.gitignore[m
[1m+++ b/.gitignore[m
[36m@@ -18,3 +18,9 @@[m [mfirebase-service-key.json[m
 gee-key.json[m
 [m
 *.bak[m
[32m+[m
[32m+[m[32mqgif_monitor_state.json[m
[32m+[m[32mqgif_monitor_history.json[m
[32m+[m[32mqgif_monitor_alerts.json[m
[32m+[m[32mqgif_monitor_cursor.json[m
[32m+[m[32mqgif_location_cache.json[m
[1mdiff --git a/frontend/src/App.js b/frontend/src/App.js[m
[1mindex 17160d9..18160b2 100644[m
[1m--- a/frontend/src/App.js[m
[1m+++ b/frontend/src/App.js[m
[36m@@ -650,7 +650,7 @@[m [mfunction MapTab({layer,activeRegion,onRegionClick,onCoordClick,searchQuery,setSe[m
               <Tooltip direction="top" className="qgif-tooltip"><b style={{color:getRiskColor(data.risk)}}>{name}</b><br/>Risk: <b>{data.risk}</b> Ãƒâ€šÃ‚Â· Sites: <b>{data.sites}</b><br/>Mercury: <b>{data.mercury} mg/L</b><br/><span style={{color:CYAN,fontSize:10}}>Click for full analysis</span></Tooltip>[m
             </Marker>[m
           ))}[m
[31m-          {showTowns&&GHANA_TOWNS.map(t=>(<Marker key={t.name} position={[t.lat,t.lng]} icon={makeTownIcon(t.type,t.name)} eventHandlers={{click:()=>onCoordClick(t.lat,t.lng,t.name)}}><Tooltip direction="top" className="qgif-tooltip"><b>{t.name}</b><br/>Pop: {t.pop.toLocaleString()}<br/>{t.region}</Tooltip></Marker>))}[m
[32m+[m[32m          {/* Town labels supplied by basemap - no hardcoded duplicate labels */}[m
           {false&&showHotspots&&MINING_HOTSPOTS.map((h,i)=>(<Marker key={i} position={[h.lat,h.lng]} icon={makeHotspotIcon(h.severity)} eventHandlers={{click:()=>onCoordClick(h.lat,h.lng,h.name)}}><Tooltip direction="top" className="qgif-hotspot"><b style={{color:RED}}>{h.name}</b><br/>Severity: {h.severity}/10<br/>{h.desc}</Tooltip></Marker>))}[m
 [m
                     {/* GHANA AUTOMATIC MINING HOTSPOTS */}[m
[36m@@ -1259,1271 +1259,461 @@[m [mfunction LawyerTab({lawyerData,lawyerLoading,runLawyer}){[m
 }[m
 [m
 function DamTab({damData,damLoading,runDam}){[m
[31m-  const [form,setForm]=useState({region:"Western Region",damName:"",damAge:15,heightMeters:45,tailingsVolumeMCubic:12,lastInspectionDays:180,rainfallLast30Days:150});[m
[31m-  const update=(k,v)=>setForm(f=>({...f,[k]:v}));[m
[31m-  return([m
[31m-    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>[m
[31m-      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Dam Collapse Risk Predictor</div>[m
[31m-      <p style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.7,marginBottom:16}}>ICOLD statistical failure model. Predicts collapse 90 days before failure.</p>[m
[31m-      <Card>[m
[31m-        <div style={{marginBottom:10}}>[m
[31m-          <Label text="REGION"/>[m
[31m-          <select value={form.region} onChange={e=>update("region",e.target.value)} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,fontFamily:FB}}>[m
[31m-            {REGIONS.map(r=><option key={r.name} value={r.name}>{r.name}</option>)}[m
[31m-          </select>[m
[31m-        </div>[m
[31m-        <div style={{marginBottom:10}}>[m
[31m-          <Label text="DAM NAME"/>[m
[31m-          <input value={form.damName} onChange={e=>update("damName",e.target.value)} placeholder="e.g. Bogoso Tailings Dam" style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>[m
[31m-        </div>[m
[31m-        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,marginBottom:10}}>[m
[31m-          {[["Dam Age (years)","damAge"],["Height (metres)","heightMeters"],["Tailings Volume (MmÃƒâ€šÃ‚Â³)","tailingsVolumeMCubic"],["Inspection Gap (days)","lastInspectionDays"],["Rainfall (mm/30d)","rainfallLast30Days"]].map(([label,key])=>([m
[31m-            <div key={key}>[m
[31m-              <Label text={label.toUpperCase()}/>[m
[31m-              <input type="number" value={form[key]} onChange={e=>update(key,Number(e.target.value))} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>[m
[31m-            </div>[m
[31m-          ))}[m
[31m-        </div>[m
[31m-        <button onClick={()=>runDam(form)} disabled={damLoading} style={{width:"100%",padding:"12px",borderRadius:8,border:"none",background:`linear-gradient(135deg,${AMBER},#CC6600)`,color:"white",fontSize:14,fontFamily:FB,fontWeight:600,cursor:"pointer",opacity:damLoading?.7:1}}>[m
[31m-          {damLoading?"Analysing...":"Run Collapse Risk Analysis"}[m
[31m-        </button>[m
[31m-      </Card>[m
[31m-      {damLoading&&<Spinner label="Running ICOLD structural failure model..."/>}[m
[31m-      {!damLoading&&damData&&!damData._error&&([m
[31m-        <div>[m
[31m-          <Card color={(SEV_C[damData.risk_level]||BORDER)+"44"}>[m
[31m-            <div style={{display:"flex",justifyContent:"space-between",marginBottom:12}}>[m
[31m-              <div>[m
[31m-                <Label text={`FAILURE RISK ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${(damData.dam_name||"").toUpperCase()}`}/>[m
[31m-                <div style={{fontFamily:FH,fontSize:52,color:SEV_C[damData.risk_level]||AMBER,lineHeight:1,fontWeight:"normal"}}>{damData.failure_probability_pct}%</div>[m
[31m-              </div>[m
[31m-              <div style={{textAlign:"right"}}>[m
[31m-                <Tag label={damData.risk_level} color={SEV_C[damData.risk_level]} bg={SEV_BG[damData.risk_level]}/>[m
[31m-                <div style={{fontFamily:FM,fontSize:11,color:RED,marginTop:10,fontWeight:600}}>{damData.days_to_critical_condition} days to critical</div>[m
[31m-              </div>[m
[31m-            </div>[m
[31m-          </Card>[m
[31m-          <Card>[m
[31m-            <Label text="STRUCTURAL FACTORS"/>[m
[31m-            {damData.structural_factors&&Object.entries(damData.structural_factors).map(([k,v])=>([m
[31m-              <div key={k} style={{marginBottom:10}}>[m
[31m-                <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>[m
[31m-                  <span style={{fontFamily:FB,fontSize:12,color:TEXT}}>{k.replace(/_/g," ")}</span>[m
[31m-                  <span style={{fontFamily:FB,fontSize:14,fontWeight:700,color:v>70?RED:v>40?AMBER:GREEN}}>{v}</span>[m
[31m-                </div>[m
[31m-                <div style={{height:5,background:"rgba(255,255,255,.04)",borderRadius:3,overflow:"hidden"}}>[m
[31m-                  <div style={{height:"100%",width:`${v}%`,background:v>70?RED:v>40?AMBER:GREEN}}/>[m
[31m-                </div>[m
[31m-              </div>[m
[31m-            ))}[m
[31m-          </Card>[m
[31m-          <Card color={RED+"33"}>[m
[31m-            <Label text="DOWNSTREAM IMPACT" color={RED}/>[m
[31m-            <MetricGrid items={[["POPULATION AT RISK",damData.downstream_impact?.population_at_risk?.toLocaleString(),RED],["FLOOD SPEED",`${damData.downstream_impact?.flood_wave_speed_kmh} km/h`,AMBER],["WARNING TIME",`${damData.downstream_impact?.warning_time_minutes} min`,RED]]}/>[m
[31m-            <InfoBox label="COMPARABLE DISASTER" value={damData.downstream_impact?.comparable_disaster} color={RED}/>[m
[31m-          </Card>[m
[31m-          <Card>[m
[31m-            <Label text="WARNING SIGNALS"/>[m
[31m-            {(damData.warning_signals||[]).map((w,i)=>([m
[31m-              <div key={i} style={{display:"flex",gap:8,padding:"8px 12px",background:P2,borderRadius:7,marginBottom:6}}>[m
[31m-                <Tag label={w.severity} color={SEV_C[w.severity]||AMBER}/>[m
[31m-                <span style={{fontFamily:FB,fontSize:12,color:TEXT,lineHeight:1.6}}>{w.signal}</span>[m
[31m-              </div>[m
[31m-            ))}[m
[31m-          </Card>[m
[31m-          <Card>[m
[31m-            <Label text="SATELLITE MONITORING"/>[m
[31m-            {(damData.satellite_indicators||[]).map((s,i)=>([m
[31m-              <div key={i} style={{background:P2,borderRadius:7,padding:"10px 12px",marginBottom:8}}>[m
[31m-                <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>[m
[31m-                  <span style={{fontFamily:FB,fontSize:13,color:TEXT}}>{s.indicator}</span>[m
[31m-                  <Tag label={s.status} color={s.status.includes("DETECTED")||s.status.includes("CONTAMINATED")?RED:s.status==="ELEVATED"?AMBER:GREEN}/>[m
[31m-                </div>[m
[31m-                <div style={{fontFamily:FM,fontSize:10,color:MUTED,marginBottom:2}}>{s.method}</div>[m
[31m-                <div style={{fontFamily:FB,fontSize:11,color:CYAN}}>{s.value}</div>[m
[31m-              </div>[m
[31m-            ))}[m
[31m-          </Card>[m
[31m-          <Card color={damData.risk_level==="CRITICAL"?RED+"33":GREEN+"22"}>[m
[31m-            <Label text="IMMEDIATE ACTIONS" color={damData.risk_level==="CRITICAL"?RED:GREEN}/>[m
[31m-            <BulletList items={damData.immediate_actions} color={damData.risk_level==="CRITICAL"?RED:GREEN} icon={damData.risk_level==="CRITICAL"?"!":"ÃƒÂ¢Ã…â€œÃ¢â‚¬Å“"}/>[m
[31m-          </Card>[m
[31m-        </div>[m
[31m-      )}[m
[31m-    </div>[m
[31m-  );[m
[31m-}[m
 [m
[31m-function InsuranceTab({insuranceData,insuranceLoading,runInsurance}){[m
[31m-  const [form,setForm]=useState({region:"Western Region",cropType:"cocoa",farmSizeHectares:2});[m
[31m-  const update=(k,v)=>setForm(f=>({...f,[k]:v}));[m
[31m-  return([m
[31m-    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>[m
[31m-      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Parametric Crop Insurance Engine</div>[m
[31m-      <p style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.7,marginBottom:16}}>Satellite-triggered insurance for Ghanaian farmers. No paperwork. Payout via mobile money within 48 hours.</p>[m
[31m-      <Card>[m
[31m-        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:10,marginBottom:14}}>[m
[31m-          <div>[m
[31m-            <Label text="REGION"/>[m
[31m-            <select value={form.region} onChange={e=>update("region",e.target.value)} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,fontFamily:FB}}>[m
[31m-              {REGIONS.map(r=><option key={r.name} value={r.name}>{r.name}</option>)}[m
[31m-            </select>[m
[31m-          </div>[m
[31m-          <div>[m
[31m-            <Label text="CROP TYPE"/>[m
[31m-            <select value={form.cropType} onChange={e=>update("cropType",e.target.value)} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,fontFamily:FB}}>[m
[31m-              {["cocoa","maize","cassava","yam","rice"].map(c=><option key={c} value={c}>{c.charAt(0).toUpperCase()+c.slice(1)}</option>)}[m
[31m-            </select>[m
[31m-          </div>[m
[31m-          <div>[m
[31m-            <Label text="FARM SIZE (HA)"/>[m
[31m-            <input type="number" min={0.5} step={0.5} value={form.farmSizeHectares} onChange={e=>update("farmSizeHectares",Number(e.target.value))} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>[m
[31m-          </div>[m
[31m-        </div>[m
[31m-        <button onClick={()=>runInsurance(form)} disabled={insuranceLoading} style={{width:"100%",padding:"12px",borderRadius:8,border:"none",background:`linear-gradient(135deg,${GREEN},#009944)`,color:"white",fontSize:14,fontFamily:FB,fontWeight:600,cursor:"pointer",opacity:insuranceLoading?.7:1}}>[m
[31m-          {insuranceLoading?"Calculating...":"Calculate Insurance & Yield"}[m
[31m-        </button>[m
[31m-      </Card>[m
[31m-      {insuranceLoading&&<Spinner label="Running satellite yield model..."/>}[m
[31m-      {!insuranceLoading&&insuranceData&&!insuranceData._error&&([m
[31m-        <div>[m
[31m-          <Card color={GREEN+"33"}>[m
[31m-            <Label text={`POLICY ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${insuranceData.crop_type?.toUpperCase()} ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${insuranceData.farm_size_ha} HA`}/>[m
[31m-            <div style={{fontFamily:FM,fontSize:10,color:CYAN,marginBottom:12}}>Policy ID: {insuranceData.policy_id}</div>[m
[31m-            <MetricGrid items={[["YIELD LOSS",`${insuranceData.yield_assessment?.yield_loss_pct}%`,RED],["EXPECTED YIELD",`${insuranceData.yield_assessment?.expected_yield_this_season_kg?.toLocaleString()} kg`,GREEN],["NORMAL YIELD",`${insuranceData.yield_assessment?.normal_yield_kg_ha} kg/ha`,CYAN]]}/>[m
[31m-          </Card>[m
[31m-          <Card>[m
[31m-            <Label text="FINANCIAL ASSESSMENT"/>[m
[31m-            <MetricGrid items={[["NORMAL REVENUE",`GHS ${insuranceData.financial_assessment?.normal_revenue_ghs?.toLocaleString()}`,CYAN],["REVENUE LOSS",`GHS ${insuranceData.financial_assessment?.revenue_loss_ghs?.toLocaleString()}`,RED],["INSURANCE PAYOUT",`GHS ${insuranceData.financial_assessment?.insurance_payout_ghs?.toLocaleString()}`,GREEN]]}/>[m
[31m-            <div style={{background:`${insuranceData.payout_conditions?.payout_will_occur?GREEN:AMBER}0a`,border:`1px solid ${insuranceData.payout_conditions?.payout_will_occur?GREEN:AMBER}22`,borderRadius:8,padding:"11px 13px"}}>[m
[31m-              <Label text="PAYOUT STATUS" color={insuranceData.payout_conditions?.payout_will_occur?GREEN:AMBER}/>[m
[31m-              <div style={{fontFamily:FB,fontSize:13,color:TEXT}}>{insuranceData.payout_conditions?.payout_will_occur?"ÃƒÂ¢Ã…â€œÃ¢â‚¬Å“ PAYOUT WILL OCCUR ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â "+insuranceData.payout_conditions?.payout_timeline:"No payout ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â yield loss below threshold"}</div>[m
[31m-            </div>[m
[31m-          </Card>[m
[31m-          <Card>[m
[31m-            <Label text="SATELLITE TRIGGERS"/>[m
[31m-            {(insuranceData.satellite_triggers||[]).map((t,i)=>([m
[31m-              <div key={i} style={{background:P2,borderRadius:8,padding:"11px 13px",marginBottom:10}}>[m
[31m-                <div style={{display:"flex",justifyContent:"space-between",marginBottom:6}}>[m
[31m-                  <span style={{fontFamily:FB,fontSize:13,fontWeight:600,color:TEXT}}>{t.trigger}</span>[m
[31m-                  <Tag label={t.current_status} color={t.current_status==="TRIGGERED"?RED:t.current_status==="NOT TRIGGERED"?GREEN:AMBER}/>[m
[31m-                </div>[m
[31m-                <div style={{fontFamily:FM,fontSize:10,color:MUTED,marginBottom:3}}>{t.satellite}</div>[m
[31m-                <div style={{fontFamily:FB,fontSize:12,color:CYAN}}>{t.current_value}</div>[m
[31m-              </div>[m
[31m-            ))}[m
[31m-          </Card>[m
[31m-          <Card color={GREEN+"22"}>[m
[31m-            <Label text="AGRONOMIC ADVICE" color={GREEN}/>[m
[31m-            <InfoBox label="SOIL SAFETY" value={insuranceData.agronomic_advice?.soil_safety}/>[m
[31m-            <InfoBox label="IRRIGATION" value={insuranceData.agronomic_advice?.irrigation_safety}/>[m
[31m-            <InfoBox label="PLANTING CALENDAR" value={insuranceData.agronomic_advice?.planting_calendar}/>[m
[31m-          </Card>[m
[31m-        </div>[m
[31m-      )}[m
[31m-    </div>[m
[31m-  );[m
[31m-}[m
[32m+[m[32m  const [form,setForm]=useState({[m
[32m+[m[32m    pitName:"Tarkwa Mining Pit",[m
[32m+[m[32m    lat:5.31,[m
[32m+[m[32m    lng:-1.99,[m
[32m+[m[32m    radius:1.5,[m
[32m+[m[32m    insar_mm_30d:""[m
[32m+[m[32m  });[m
 [m
[31m-function AirTab({airData,airLoading,runAir}){[m
[31m-  const [region,setRegion]=useState("Western Region");[m
[31m-  const aqiColor=aqi=>aqi>150?RED:aqi>100?AMBER:aqi>50?"#F5C842":GREEN;[m
[31m-  return([m
[31m-    <div 