/* eslint-disable */
import { useState, useEffect, useCallback, useRef } from "react";
import { MapContainer, TileLayer, Marker, CircleMarker, Tooltip, Popup, useMapEvents } from "react-leaflet";
import L from "leaflet";
import { saveCNNTile, getCNNTiles, getTileStats } from "./firebase";
import "./qgif-theme.css";

// DESIGN TOKENS
const BG="#07111F",PANEL="#0B1728",P2="#102033";
const CYAN="#2563EB",GREEN="#10B981",AMBER="#F59E0B",RED="#DC2626",PURPLE="#7C3AED";
const TEXT="#F8FAFC",TEXT2="#CBD5E1",MUTED="#7F93AA";
const BORDER="#1E344A",BORDER2="#29445D";

// TYPOGRAPHY
const FH="'Inter','Segoe UI',Arial,sans-serif";
const FB="'Inter','Segoe UI',Arial,sans-serif";
const FM="'Segoe UI','Inter',Arial,sans-serif";


const STAGE_B_RESULTS=[
  {
    key:"vqc",
    name:"Variational Quantum Classifier",
    short:"VQC",
    family:"Quantum",
    accuracy:83.78,
    precision:78.95,
    recall:88.24,
    specificity:80.00,
    f1:83.33,
    auc:91.76,
    tn:16,fp:4,fn:2,tp:15,
    color:PURPLE
  },
  {
    key:"xgboost",
    name:"XGBoost",
    short:"XGBoost",
    family:"Classical ML",
    accuracy:83.78,
    precision:86.67,
    recall:76.47,
    specificity:90.00,
    f1:81.25,
    auc:88.24,
    tn:18,fp:2,fn:4,tp:13,
    color:AMBER
  },
  {
    key:"random_forest",
    name:"Random Forest",
    short:"Random Forest",
    family:"Classical ML",
    accuracy:75.68,
    precision:75.00,
    recall:70.59,
    specificity:80.00,
    f1:72.73,
    auc:87.06,
    tn:16,fp:4,fn:5,tp:12,
    color:GREEN
  },
  {
    key:"quantum_kernel_svm",
    name:"Quantum Kernel SVM",
    short:"Q-Kernel SVM",
    family:"Quantum",
    accuracy:70.27,
    precision:66.67,
    recall:70.59,
    specificity:70.00,
    f1:68.57,
    auc:80.59,
    tn:14,fp:6,fn:5,tp:12,
    color:"#7898D4"
  },
  {
    key:"cnn",
    name:"Convolutional Neural Network",
    short:"CNN",
    family:"Deep Learning",
    accuracy:70.27,
    precision:66.67,
    recall:70.59,
    specificity:70.00,
    f1:68.57,
    auc:74.71,
    tn:14,fp:6,fn:5,tp:12,
    color:"#58B6A8"
  },
  {
    key:"hybrid_quantum_mlp",
    name:"Hybrid Quantum MLP",
    short:"HQ-MLP",
    family:"Hybrid Quantum",
    accuracy:64.86,
    precision:61.11,
    recall:64.71,
    specificity:65.00,
    f1:62.86,
    auc:72.65,
    tn:13,fp:7,fn:6,tp:11,
    color:"#9B82D6"
  },
  {
    key:"hybrid_quantum_cnn",
    name:"Hybrid Quantum CNN",
    short:"HQ-CNN",
    family:"Hybrid Quantum",
    accuracy:56.76,
    precision:52.38,
    recall:64.71,
    specificity:50.00,
    f1:57.89,
    auc:65.29,
    tn:10,fp:10,fn:6,tp:11,
    color:"#8A72BC"
  },
  {
    key:"mlp",
    name:"MLP Neural Network",
    short:"MLP",
    family:"Classical Neural Network",
    accuracy:54.05,
    precision:50.00,
    recall:35.29,
    specificity:70.00,
    f1:41.38,
    auc:58.82,
    tn:14,fp:6,fn:11,tp:6,
    color:"#6E91B8"
  },
  {
    key:"gee_baseline",
    name:"GEE Spectral Baseline",
    short:"GEE Baseline",
    family:"Rule Baseline",
    accuracy:37.84,
    precision:35.00,
    recall:41.18,
    specificity:35.00,
    f1:37.84,
    auc:37.06,
    tn:7,fp:13,fn:10,tp:7,
    color:MUTED
  }
];

const STAGE_B_SUMMARY={
  observations:37,
  mining:17,
  notMining:20,
  spatialSites:9,
  miningSites:4,
  controlSites:5,
  sentinelChips:37,
  uniqueImageHashes:37,
  evaluation:"4-fold site-disjoint evaluation",
  leakage:"PASSED",
  quantumExecution:"4-qubit classical state-vector simulation",
  physicalQuantumHardware:false
};

const STAGE_B_LIVE_METRICS={
  gee_baseline:{accuracy_pct:37.84,f1_pct:37.84,roc_auc:"37.06%"},
  random_forest:{accuracy_pct:75.68,f1_pct:72.73,roc_auc:"87.06%"},
  xgboost:{accuracy_pct:83.78,f1_pct:81.25,roc_auc:"88.24%"},
  mlp:{accuracy_pct:54.05,f1_pct:41.38,roc_auc:"58.82%"},
  cnn:{accuracy_pct:70.27,f1_pct:68.57,roc_auc:"74.71%"}
};
const SEV_C={CRITICAL:RED,HIGH:"#F97316",MEDIUM:AMBER,LOW:GREEN};
const SEV_BG={CRITICAL:"rgba(239,68,68,.1)",HIGH:"rgba(249,115,22,.1)",MEDIUM:"rgba(245,158,11,.08)",LOW:"rgba(34,197,94,.08)"};
const IMP_C={TRANSFORMATIONAL:CYAN,CRITICAL:RED,"MAJOR IMPROVEMENT":GREEN,POSITIVE:PURPLE,HIGH:AMBER,MEDIUM:"#F59E0B"};

const ROLES=[
  {key:"government",label:"Government Official",icon:"GOV",color:CYAN,desc:"Policy briefings, budget decisions",prompts:["Which regions face the highest risk?","What is the cost of illegal mining?","Which issues need emergency action?","What reporting obligations is Ghana failing?"]},
  {key:"epa",label:"EPA Officer",icon:"EPA",color:AMBER,desc:"Enforcement, violations, evidence",prompts:["All active violations with GPS","Which miners risk permit revocation?","What evidence exists for prosecution?","Which water bodies exceed legal limits?"]},
  {key:"miner",label:"Licensed Miner",icon:"MIN",color:"#F5C842",desc:"Compliance, ESG, licence protection",prompts:["What is our compliance score?","How do we compare to peer operators?","Which ESG data do we need?","What actions protect our licence?"]},
  {key:"ngo",label:"NGO / Dev Bank",icon:"NGO",color:PURPLE,desc:"Impact, vulnerability, carbon MRV",prompts:["Which communities are most vulnerable?","What is the carbon credit potential?","How many SDGs are impacted?","Which intervention prevents most disease per dollar?"]},
  {key:"doctor",label:"Doctor / Health",icon:"MED",color:GREEN,desc:"Disease prediction, clinical protocols",prompts:["Which communities will present mercury cases?","What tests should I order?","How many waterborne cases to expect?","What are the neurological risks for children?"]},
  {key:"farmer",label:"Farmer",icon:"AGR",color:"#F5C842",desc:"Irrigation safety, crop advice, yield",prompts:["Is my irrigation water safe?","Which crops are safe to grow?","What should I plant this season?","How will rainfall change?"]},
];

const LAYERS=[
  {key:"all",icon:"Q",label:"All Threats"},{key:"mining",icon:"M",label:"Illegal Mining"},
  {key:"health",icon:"H",label:"Public Health"},{key:"water",icon:"W",label:"Water Security"},
  {key:"food",icon:"F",label:"Food & Agriculture"},{key:"climate",icon:"C",label:"Climate Risk"},
  {key:"conflict",icon:"X",label:"Conflict"},{key:"carbon",icon:"T",label:"Carbon & Forest"},
  {key:"disease",icon:"D",label:"Disease"},{key:"economy",icon:"E",label:"Economic Risk"},
];

const REGIONS=[
  {name:"Western Region",risk:"CRITICAL"},{name:"Eastern Region",risk:"HIGH"},
  {name:"Central Region",risk:"HIGH"},{name:"Ashanti Region",risk:"MEDIUM"},
  {name:"Brong-Ahafo",risk:"MEDIUM"},{name:"Greater Accra",risk:"MEDIUM"},
  {name:"Volta Region",risk:"LOW"},{name:"Northern Region",risk:"LOW"},
  {name:"Upper East Region",risk:"LOW"},{name:"Upper West Region",risk:"LOW"},
  {name:"Oti Region",risk:"MEDIUM"},{name:"Bono East",risk:"MEDIUM"},
];

const SCENARIOS=[
  {key:"mining_doubles",label:"Mining Doubles",icon:"Mining",desc:"What if illegal mining doubles?"},
  {key:"river_cleaned",label:"River Cleanup",icon:"Water",desc:"What if we clean the river?"},
  {key:"mining_banned",label:"Enforcement",icon:"EPA",desc:"What if EPA eliminates illegal mining?"},
  {key:"reforestation",label:"Reforestation",icon:"Forest",desc:"What if we restore 50,000 hectares?"},
];


function Tag({label,color=CYAN,bg}){
  return <span style={{fontFamily:FM,fontSize:10,padding:"3px 9px",borderRadius:4,fontWeight:600,background:bg||`${color}18`,color,border:`1px solid ${color}33`,whiteSpace:"nowrap"}}>{label}</span>;
}
function Spinner({label}){
  return(
    <div style={{display:"flex",flexDirection:"column",alignItems:"center",padding:"50px 20px",gap:16}}>
      <div style={{width:52,height:52,position:"relative"}}>
        {[[52,CYAN,".9s"],[38,PURPLE,"1.3s"],[26,GREEN,"1.7s"]].map(([sz,col,dur],i)=>(
          <div key={i} style={{position:"absolute",width:sz,height:sz,top:"50%",left:"50%",borderRadius:"50%",border:"2px solid transparent",[i===0?"borderTopColor":i===1?"borderRightColor":"borderBottomColor"]:col,animation:`qspin ${dur} linear infinite`,transform:"translate(-50%,-50%)"}}/>
        ))}
      </div>
      <div style={{fontFamily:FB,fontSize:13,color:MUTED,textAlign:"center",lineHeight:1.7}}>{label}</div>
    </div>
  );
}
function Card({children,color=BORDER,style={}}){
  return <div style={{background:PANEL,border:`1px solid ${color}`,borderRadius:12,padding:18,marginBottom:14,...style}}>{children}</div>;
}
function Label({text,color=MUTED}){
  return <div style={{fontFamily:FM,fontSize:9,color,letterSpacing:".07em",marginBottom:6}}>{text}</div>;
}
function MetricGrid({items}){
  return(
    <div style={{display:"grid",gridTemplateColumns:`repeat(${Math.min(items.length,3)},1fr)`,gap:8,marginBottom:12}}>
      {items.map(([l,v,col,sub],i)=>(
        <div key={i} style={{background:P2,borderRadius:8,padding:"10px 12px"}}>
          <Label text={l}/>
          <div style={{fontFamily:FB,fontSize:15,fontWeight:700,color:col||CYAN,lineHeight:1.2}}>{v}</div>
          {sub&&<div style={{fontFamily:FB,fontSize:10,color:MUTED,marginTop:3}}>{sub}</div>}
        </div>
      ))}
    </div>
  );
}
function ModelComparisonPanel({comparison}){
  if(!comparison?.models) return null;
  const order=[
    ["gee_baseline","GEE Spectral Baseline",CYAN,"Rule-based spectral baseline"],
    ["random_forest","Random Forest",GREEN,"400-tree ensemble"],
    ["xgboost","XGBoost",AMBER,"Gradient-boosted trees"],
  ["mlp","MLP Neural Network",PURPLE,"64 -> 32 -> 16 neurons"],
  ["cnn","CNN Tile Classifier","#14B8A6","Convolutional classifier on derived 64x64 tiles"],
  ];
  const models=comparison.models;
    return(
    <div style={{marginBottom:10}}>
      <div style={{display:"flex",justifyContent:"space-between",gap:12,alignItems:"flex-start",marginBottom:12,flexWrap:"wrap"}}>
        <div>
          <div style={{fontFamily:FH,fontSize:14,fontWeight:700,color:TEXT,letterSpacing:"-.01em"}}>Live Model Comparison</div>
          <div style={{fontFamily:FB,fontSize:11,color:MUTED,marginTop:3}}>Same live Sentinel-2 measurements evaluated by five detection methods</div>
        </div>
        <Tag label={`${comparison.consensus?.mining_votes||0}/${comparison.consensus?.total_methods||5} mining votes`} color={comparison.consensus?.classification==="MINING"?RED:GREEN}/>
      </div>
      <div style={{display:"grid",gridTemplateColumns:"1fr",gap:9}}>
        {order.map(([key,label,color,desc])=>{
          const m=models[key];
          if(!m||m.status==="NOT_AVAILABLE") return null;
          const mining=m.prediction==="MINING";
          const ev=STAGE_B_LIVE_METRICS[key]||m.evaluation||{};
          return(
            <div key={key} style={{background:"rgba(255,255,255,.025)",borderRadius:10,padding:"11px 12px",border:`1px solid ${m.is_best_current_model?color:BORDER}`,position:"relative"}}>
              <div style={{display:"flex",justifyContent:"space-between",gap:8,alignItems:"flex-start"}}>
                <div>
                  <div style={{fontFamily:FH,fontSize:12,fontWeight:700,color}}>{label}</div>
                  <div style={{fontFamily:FB,fontSize:10,color:MUTED,marginTop:2}}>{desc}</div>
                </div>
                {m.is_best_current_model&&<Tag label="Best validation model" color={color}/>} 
              </div>
              <div style={{display:"grid",gridTemplateColumns:"1.15fr .85fr",gap:10,marginTop:10,alignItems:"center"}}>
                <div>
                  <div style={{fontFamily:FB,fontSize:9,color:MUTED,marginBottom:3,textTransform:"uppercase",letterSpacing:".05em"}}>Live location result</div>
                  <div style={{display:"flex",alignItems:"center",gap:8,flexWrap:"wrap"}}>
                    <div style={{fontFamily:FH,fontSize:25,fontWeight:800,color:mining?RED:GREEN,lineHeight:1}}>{m.mining_probability_pct}<span style={{fontSize:12,color:MUTED}}>%</span></div>
                    <Tag label={m.prediction} color={mining?RED:GREEN}/>
                  </div>
                  <div style={{fontFamily:FB,fontSize:9,color:MUTED,marginTop:4}}>Mining probability for this clicked location</div>
                </div>
                <div style={{background:P2,borderRadius:8,padding:"8px 9px"}}>
                  <div style={{fontFamily:FB,fontSize:9,color:MUTED,marginBottom:5}}>Validation performance</div>
                  <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:5}}>
<div><div style={{fontFamily:FB,fontSize:8,color:MUTED}}>Accuracy</div><div style={{fontFamily:FH,fontSize:11,fontWeight:700,color:TEXT2}}>{ev.accuracy_pct!==undefined?`${ev.accuracy_pct}%`:"-"}</div></div>
<div><div style={{fontFamily:FB,fontSize:8,color:MUTED}}>F1</div><div style={{fontFamily:FH,fontSize:11,fontWeight:700,color:TEXT2}}>{ev.f1_pct!==undefined?`${ev.f1_pct}%`:"-"}</div></div>
<div><div style={{fontFamily:FB,fontSize:8,color:MUTED}}>AUC</div><div style={{fontFamily:FH,fontSize:11,fontWeight:700,color:TEXT2}}>{ev.roc_auc!==undefined?ev.roc_auc:"-"}</div></div>
<div style={{
  gridColumn:"1 / -1",
  fontFamily:FM,
  fontSize:7,
  color:MUTED,
  lineHeight:1.45,
  marginTop:5,
  paddingTop:5,
  borderTop:`1px solid ${BORDER}`
}}>
  <b style={{color:TEXT2}}>Accuracy:</b> percentage of all validation samples classified correctly.<br/>
  <span style={{color:CYAN}}>Formula: (TP + TN) / (TP + TN + FP + FN)</span><br/>
  <b style={{color:TEXT2}}>Precision:</b> of all predicted MINING cases, how many were actually MINING.<br/>
  <span style={{color:CYAN}}>Formula: TP / (TP + FP)</span><br/>
  <b style={{color:TEXT2}}>Recall:</b> of all actual MINING cases, how many the model detected.<br/>
  <span style={{color:CYAN}}>Formula: TP / (TP + FN)</span><br/>
  <b style={{color:TEXT2}}>F1 Score:</b> balances Precision and Recall.<br/>
  <span style={{color:CYAN}}>Formula: 2 x (Precision x Recall) / (Precision + Recall)</span><br/>
  <b style={{color:TEXT2}}>AUC:</b> Area Under the ROC Curve. Measures how well the model separates MINING from NOT MINING. Values closer to 1 indicate stronger discrimination.
</div>
                  </div>
                </div>
              </div>
              <div style={{height:5,background:"rgba(255,255,255,.05)",borderRadius:4,overflow:"hidden",marginTop:9}}>
                <div style={{height:"100%",width:`${m.mining_probability_pct||0}%`,background:mining?RED:GREEN,borderRadius:4}}/>
              </div>
            </div>
          );
        })}
      </div>
      <div style={{marginTop:9,padding:"8px 10px",background:`${CYAN}08`,border:`1px solid ${CYAN}22`,borderRadius:8,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.55}}>
        The large percentage is the <b style={{color:TEXT2}}>location-specific inference</b>. Accuracy, F1 and AUC shown here are the frozen <b style={{color:TEXT2}}>Stage-B site-disjoint validation metrics</b>. Live inference and experimental validation are reported separately.
      </div>
    </div>
  );
}

function InfoBox({label,value,color=CYAN}){
  return(
    <div style={{background:P2,borderRadius:7,padding:"10px 12px",marginBottom:8}}>
      <Label text={label} color={color}/>
      <div style={{fontFamily:FB,fontSize:13,color:TEXT,lineHeight:1.65}}>{value}</div>
    </div>
  );
}
function BulletList({items,color=CYAN,icon="-"}){
  return(
    <div>
      {(items||[]).map((item,i)=>(
        <div key={i} style={{display:"flex",gap:8,padding:"6px 10px",background:P2,borderRadius:6,marginBottom:5}}>
          <span style={{color,flexShrink:0,fontSize:12}}>{icon}</span>
          <span style={{fontFamily:FB,fontSize:12,color:TEXT,lineHeight:1.6}}>{typeof item==="object"?item.signal||item.event||item.action||item.indicator||JSON.stringify(item):item}</span>
        </div>
      ))}
    </div>
  );
}

// Global constants for Leaflet map
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
});

// Sentinel-2 satellite imagery
// PROFESSIONAL MAP SYSTEM ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Full Ghana Coverage
// ÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚ÂÃƒÂ¢Ã¢â‚¬Â¢Ã‚Â

// Fix Leaflet default icon
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl:'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl:'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl:'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
});

// All 12 Ghana regions with full data
const REGION_COORDS={
  'Western Region':    {lat:5.31,  lng:-1.99, risk:'CRITICAL',sites:38,mercury:0.082,pop:800000,  capital:'Sekondi-Takoradi',river:'Pra and Ankobra'},
  'Eastern Region':    {lat:6.16,  lng:-0.55, risk:'HIGH',    sites:14,mercury:0.034,pop:1200000, capital:'Koforidua',         river:'Birim and Densu'},
  'Central Region':    {lat:5.55,  lng:-1.02, risk:'HIGH',    sites:11,mercury:0.028,pop:1200000, capital:'Cape Coast',         river:'Offin River'},
  'Ashanti Region':    {lat:6.69,  lng:-1.62, risk:'MEDIUM',  sites:7, mercury:0.018,pop:3800000, capital:'Kumasi',             river:'Oda and Offin'},
  'Brong-Ahafo':       {lat:7.47,  lng:-2.33, risk:'MEDIUM',  sites:4, mercury:0.012,pop:900000,  capital:'Sunyani',            river:'Tano and Black Volta'},
  'Greater Accra':     {lat:5.55,  lng:-0.20, risk:'MEDIUM',  sites:3, mercury:0.009,pop:5400000, capital:'Accra',              river:'Densu and Weija Lake'},
  'Volta Region':      {lat:6.59,  lng:0.45,  risk:'LOW',     sites:2, mercury:0.004,pop:1600000, capital:'Ho',                 river:'Volta Lake and Oti'},
  'Northern Region':   {lat:9.40,  lng:-0.85, risk:'LOW',     sites:1, mercury:0.003,pop:2400000, capital:'Tamale',             river:'White and Black Volta'},
  'Upper East Region': {lat:10.78, lng:-0.87, risk:'LOW',     sites:1, mercury:0.002,pop:1100000, capital:'Bolgatanga',         river:'Red Volta'},
  'Upper West Region': {lat:10.25, lng:-2.32, risk:'LOW',     sites:1, mercury:0.002,pop:700000,  capital:'Wa',                 river:'Black Volta upper'},
  'Oti Region':        {lat:8.45,  lng:0.30,  risk:'MEDIUM',  sites:3, mercury:0.008,pop:600000,  capital:'Dambai',             river:'Oti River'},
  'Bono East':         {lat:7.75,  lng:-1.20, risk:'MEDIUM',  sites:3, mercury:0.010,pop:1100000, capital:'Kintampo',           river:'Tano River'},
};

// Major towns and cities with population and type
const GHANA_TOWNS=[
  {name:'Accra',        lat:5.6037, lng:-0.1870, type:'capital',   pop:2500000, region:'Greater Accra'},
  {name:'Kumasi',       lat:6.6885, lng:-1.6244, type:'city',      pop:3500000, region:'Ashanti Region'},
  {name:'Tamale',       lat:9.4008, lng:-0.8393, type:'city',      pop:370000,  region:'Northern Region'},
  {name:'Takoradi',     lat:4.9016, lng:-1.7749, type:'city',      pop:445000,  region:'Western Region'},
  {name:'Cape Coast',   lat:5.1053, lng:-1.2466, type:'city',      pop:170000,  region:'Central Region'},
  {name:'Sunyani',      lat:7.3349, lng:-2.3123, type:'city',      pop:89000,   region:'Brong-Ahafo'},
  {name:'Koforidua',    lat:6.0940, lng:-0.2574, type:'city',      pop:87000,   region:'Eastern Region'},
  {name:'Ho',           lat:6.6011, lng:0.4714,  type:'city',      pop:78000,   region:'Volta Region'},
  {name:'Bolgatanga',   lat:10.785, lng:-0.8514, type:'city',      pop:65000,   region:'Upper East Region'},
  {name:'Wa',           lat:10.060, lng:-2.5000, type:'city',      pop:107000,  region:'Upper West Region'},
  {name:'Tarkwa',       lat:5.3059, lng:-1.9889, type:'mining',    pop:50000,   region:'Western Region'},
  {name:'Obuasi',       lat:6.2013, lng:-1.6803, type:'mining',    pop:60000,   region:'Ashanti Region'},
  {name:'Prestea',      lat:5.4333, lng:-2.1500, type:'mining',    pop:25000,   region:'Western Region'},
  {name:'Bogoso',       lat:5.5333, lng:-2.0167, type:'mining',    pop:20000,   region:'Western Region'},
  {name:'Dunkwa',       lat:5.9667, lng:-1.7833, type:'mining',    pop:30000,   region:'Central Region'},
  {name:'Konongo',      lat:6.6167, lng:-1.2167, type:'mining',    pop:35000,   region:'Ashanti Region'},
  {name:'Bibiani',      lat:6.4667, lng:-2.3333, type:'mining',    pop:28000,   region:'Western Region'},
  {name:'Techiman',     lat:7.5833, lng:-1.9333, type:'town',      pop:85000,   region:'Brong-Ahafo'},
  {name:'Berekum',      lat:7.4500, lng:-2.5833, type:'town',      pop:50000,   region:'Brong-Ahafo'},
  {name:'Kintampo',     lat:8.0500, lng:-1.7167, type:'town',      pop:35000,   region:'Bono East'},
  {name:'Salaga',       lat:8.5500, lng:-0.5167, type:'town',      pop:20000,   region:'Northern Region'},
  {name:'Yendi',        lat:9.4430, lng:-0.0103, type:'town',      pop:35000,   region:'Northern Region'},
  {name:'Navrongo',     lat:10.894, lng:-1.0921, type:'town',      pop:25000,   region:'Upper East Region'},
  {name:'Bawku',        lat:11.059, lng:-0.2424, type:'town',      pop:46000,   region:'Upper East Region'},
  {name:'Lawra',        lat:10.638, lng:-2.8965, type:'town',      pop:15000,   region:'Upper West Region'},
  {name:'Hohoe',        lat:7.1511, lng:0.4739,  type:'town',      pop:44000,   region:'Volta Region'},
  {name:'Keta',         lat:5.9167, lng:1.0000,  type:'town',      pop:20000,   region:'Volta Region'},
  {name:'Nkawkaw',      lat:6.5500, lng:-0.7667, type:'town',      pop:35000,   region:'Eastern Region'},
  {name:'Suhum',        lat:6.0416, lng:-0.4529, type:'town',      pop:25000,   region:'Eastern Region'},
  {name:'Kasoa',        lat:5.5333, lng:-0.4167, type:'town',      pop:134000,  region:'Greater Accra'},
  {name:'Tema',         lat:5.6698, lng:-0.0166, type:'city',      pop:160000,  region:'Greater Accra'},
  {name:'Winneba',      lat:5.3483, lng:-0.6228, type:'town',      pop:50000,   region:'Central Region'},
  {name:'Elmina',       lat:5.0844, lng:-1.3469, type:'town',      pop:33000,   region:'Central Region'},
  {name:'Assin Fosu',   lat:5.6965, lng:-1.2930, type:'town',      pop:25000,   region:'Central Region'},
  {name:'Dambai',       lat:7.9676, lng:0.1732,  type:'town',      pop:15000,   region:'Oti Region'},
  {name:'Nkwanta',      lat:8.2500, lng:0.1500,  type:'town',      pop:20000,   region:'Oti Region'},
];

// Major rivers with contamination data
// Known illegal mining hotspots
const MINING_HOTSPOTS=[
  {lat:5.31, lng:-1.99, severity:10, name:'Tarkwa Mining Zone',     sites:38, desc:'Largest illegal mining concentration in Ghana'},
  {lat:5.43, lng:-2.14, severity:9,  name:'Prestea-Bogoso Corridor',sites:12, desc:'High mercury contamination in Ankobra tributary'},
  {lat:6.20, lng:-1.68, severity:8,  name:'Obuasi Periphery',       sites:8,  desc:'Illegal operations around licensed AngloGold boundary'},
  {lat:5.97, lng:-1.78, severity:8,  name:'Dunkwa Mining Belt',     sites:7,  desc:'Active galamsey along Offin River'},
  {lat:6.46, lng:-2.33, severity:7,  name:'Bibiani Area',           sites:5,  desc:'Small-scale mining expanding into forest reserve'},
  {lat:6.62, lng:-1.22, severity:6,  name:'Konongo Corridor',       sites:4,  desc:'Mercury detected in Oda River tributaries'},
  {lat:7.75, lng:-1.20, severity:5,  name:'Bono East Expansion',    sites:3,  desc:'New illegal sites identified via satellite 2024'},
  {lat:8.45, lng:0.30,  severity:4,  name:'Oti River Zone',         sites:3,  desc:'Cross-border mining activity detected'},
];


// === TRAINED MINING SITES START ===
const TRAINED_MINING_SITES = [];

function makeTrainedMiningIcon(){
  return L.divIcon({
    className:"",
    html:`<div style="
      width:16px;
      height:16px;
      border-radius:50%;
      background:#ef2929;
      border:2px solid #ffffff;
      box-shadow:
        0 0 9px rgba(239,41,41,.95),
        0 0 20px rgba(239,41,41,.65);
      animation:pulse 1.8s infinite;
    "></div>`,
    iconSize:[16,16],
    iconAnchor:[8,8]
  });
}
// === TRAINED MINING SITES END ===

function getRiskColor(risk){
  return{CRITICAL:'#E83A3A',HIGH:'#F07020',MEDIUM:'#F5C842',LOW:'#00E87A'}[risk]||'#4A6880';
}

function makeRegionIcon(risk,sites,isActive){
  const color=isActive?'#00C8F0':getRiskColor(risk);
  const size=isActive?38:risk==='CRITICAL'?32:risk==='HIGH'?26:22;
  const glow=isActive?`0 0 20px #00C8F0, 0 0 40px #00C8F088`:`0 0 ${risk==='CRITICAL'?14:8}px ${color}88`;
  return L.divIcon({
    className:'',
    html:`<div style="width:${size}px;height:${size}px;background:${color};border:2.5px solid white;border-radius:50%;display:flex;align-items:center;justify-content:center;color:white;font-size:${size>26?11:9}px;font-weight:bold;box-shadow:${glow};cursor:pointer;transition:all 0.3s;">${sites}</div>`,
    iconSize:[size,size],iconAnchor:[size/2,size/2],
  });
}

function makeTownIcon(type,name){
  const fontSize =
    type==="capital" ? 11 :
    type==="city" ? 10 : 9;

  const weight =
    type==="capital" || type==="city"
      ? 700
      : 500;

  return L.divIcon({
    className:"",
    html:`<div style="
      pointer-events:none;
      color:#F8FAFC;
      font-size:${fontSize}px;
      font-family:'Segoe UI',Arial,sans-serif;
      font-weight:${weight};
      white-space:nowrap;
      text-shadow:
        0 1px 3px #000,
        0 0 5px #000,
        0 0 8px #000;
    ">${name}</div>`,
    iconSize:[120,18],
    iconAnchor:[0,9]
  });
}

function makeHotspotIcon(miningVotePct=0){
  const vote=Math.max(0,Math.min(100,Number(miningVotePct)||0));

  // Satellite/model-driven visual strength
  const strength=vote/100;
  const size=12+(strength*10);
  const opacity=0.55+(strength*0.45);

  return L.divIcon({
    className:'',
    html:`<div style="
      width:${size}px;
      height:${size}px;
      border-radius:50%;
      background:rgba(220,38,38,${opacity});
      border:2px solid rgba(255,255,255,.95);
      box-shadow:
        0 0 ${8+(strength*16)}px rgba(220,38,38,${opacity}),
        0 0 ${14+(strength*22)}px rgba(220,38,38,.35);
      animation:pulse 1.8s infinite;
    "></div>`,
    iconSize:[size,size],
    iconAnchor:[size/2,size/2]
  });
}

// Click-anywhere handler component
function ClickHandler({onMapClick}){
  useMapEvents({click:(e)=>{onMapClick(e.latlng.lat,e.latlng.lng);}});
  return null;
}

function FlyToHandler({center}){
  const map=useMapEvents({});
  useEffect(()=>{
    if(center&&center.length>=2){
      // Only pan to location, don't zoom in ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â prevents unwanted zoom behaviour
      map.panTo([center[0],center[1]],{animate:true,duration:0.5});
    }
  },[center,map]);
  return null;
}


function terraMiningColor(cell){
  const prediction = String(cell?.prediction || "").toUpperCase();
  const transition = String(cell?.transition || "").toUpperCase();
  const streak = Number(cell?.recovery_streak || 0);

  if (prediction === "MINING") {
    return "#ef4444";
  }

  const recovering =
    transition.includes("RECOVERING") ||
    (
      String(cell?.previous_prediction || "").toUpperCase() === "MINING" &&
      prediction === "NOT_MINING"
    );

  if (recovering) {
    if (streak >= 3) return "#facc15";
    if (streak === 2) return "#f59e0b";
    return "#f97316";
  }

  return null;
}

function terraMiningTitle(cell){
  const prediction = String(cell?.prediction || "").toUpperCase();
  const transition = String(cell?.transition || "").toUpperCase();
  const streak = Number(cell?.recovery_streak || 0);

  if (prediction === "MINING") {
    if (
      transition.includes("STALE") ||
      transition.includes("AGING")
    ) {
      return "MINING HOTSPOT ? STALE OBSERVATION";
    }

    if (transition === "NEW_MINING") {
      return "NEW MINING-LIKE DISTURBANCE";
    }

    return "MINING HOTSPOT";
  }

  if (
    transition.includes("RECOVERING") ||
    String(cell?.previous_prediction || "").toUpperCase() === "MINING"
  ) {
    if (streak >= 3) return "RECOVERING MINING AREA";
    if (streak === 2) return "MINING ACTIVITY DECLINING";
    return "POSSIBLE MINING INACTIVITY";
  }

  return "MONITORED LOCATION";
}

function MapTab({layer,activeRegion,onRegionClick,onCoordClick,searchQuery,setSearchQuery,mapCenter,setMapCenter,showHotspots,setShowHotspots,showTowns,setShowTowns,clickedCoord,satLoading,satData,newMiningDetections=[],ghanaMonitorCells=[]}){
  const [hovered,setHovered]=useState(null);

  // ==========================================================
  // TERRAGUARD AI - SENTINEL-2 AUTOMATIC MAP DATA ONLY
  // ==========================================================

  // Only genuine temporal mining alerts are allowed on the map.
  // These come from the automatic monitor:
  // previous NOT_MINING -> newer Sentinel-2 MINING.
  const automaticMiningAlerts =
    (Array.isArray(newMiningDetections) ? newMiningDetections : [])
      .filter(d => {
        const isMining =
          String(
            d?.consensus?.prediction ||
            d?.observed_prediction ||
            d?.prediction ||
            ""
          ).toUpperCase() === "MINING";

        const freshness =
          String(d?.freshness_status || "").toUpperCase();

        // If freshness is known, only FRESH detections may be red.
        if (freshness && freshness !== "FRESH") {
          return false;
        }

        if (d?.alert_eligible === false) {
          return false;
        }

        return isMining;
      });

  // Latest satellite acquisition date reported by the
  // autonomous Sentinel-2 monitoring pipeline.
  const monitorSatelliteDates =
    (Array.isArray(ghanaMonitorCells) ? ghanaMonitorCells : [])
      .map(c => c?.satellite_date)
      .filter(Boolean)
      .sort();

  const latestSatelliteDate =
    monitorSatelliteDates.length
      ? monitorSatelliteDates[monitorSatelliteDates.length - 1]
      : (satData?.satellite_date || "Waiting for Sentinel-2");
 // eslint-disable-line

  // Desktop Leaflet map only
  const MAP_REGIONS=[
    {name:"Upper West Region",risk:"LOW",d:"M130,58 L285,58 L295,100 L275,162 L245,202 L205,222 L165,212 L135,192 L115,152 L115,100 Z"},
    {name:"Upper East Region",risk:"LOW",d:"M285,58 L445,58 L455,82 L465,132 L445,182 L405,202 L365,212 L325,202 L295,182 L275,162 L295,100 Z"},
    {name:"Northern Region",risk:"LOW",d:"M115,152 L135,192 L165,212 L205,222 L245,202 L275,162 L295,182 L325,202 L365,212 L405,202 L445,182 L465,202 L475,262 L455,322 L425,362 L385,382 L345,372 L305,362 L265,352 L225,342 L185,322 L155,292 L133,252 L118,212 Z"},
    {name:"Brong-Ahafo",risk:"MEDIUM",d:"M133,252 L155,292 L185,322 L225,342 L265,352 L305,362 L345,372 L385,382 L425,362 L455,372 L475,412 L465,452 L435,472 L395,462 L355,452 L315,442 L275,432 L235,422 L195,402 L165,382 L143,352 L128,312 Z"},
    {name:"Ashanti Region",risk:"MEDIUM",d:"M195,402 L235,422 L275,432 L315,442 L355,452 L395,462 L435,472 L455,512 L445,552 L415,572 L375,562 L335,552 L295,542 L255,532 L215,512 L188,482 L183,452 Z"},
    {name:"Eastern Region",risk:"HIGH",d:"M335,552 L375,562 L415,572 L455,562 L475,592 L485,632 L465,662 L435,672 L405,662 L375,642 L345,622 L323,594 L318,568 Z"},
    {name:"Oti Region",risk:"MEDIUM",d:"M455,322 L475,262 L505,222 L545,192 L575,212 L585,272 L575,342 L555,412 L535,472 L515,512 L495,552 L485,582 L485,632 L465,662 L435,672 L415,572 L455,512 L455,462 L475,412 L465,362 Z"},
    {name:"Western Region",risk:"CRITICAL",d:"M143,472 L188,482 L215,512 L255,532 L295,542 L318,568 L323,594 L313,624 L293,652 L263,672 L233,682 L203,672 L173,642 L153,612 L138,572 L128,532 L133,492 Z"},
    {name:"Central Region",risk:"HIGH",d:"M313,624 L343,622 L375,642 L405,662 L415,692 L395,722 L365,732 L335,722 L308,702 L298,672 L293,652 Z"},
    {name:"Greater Accra",risk:"MEDIUM",d:"M415,692 L435,672 L465,662 L495,672 L505,702 L495,727 L468,742 L442,737 L418,722 Z"},
    {name:"Volta Region",risk:"LOW",d:"M455,362 L475,412 L455,462 L455,512 L415,572 L395,462 L435,472 L455,452 L465,372 Z"},
    {name:"Bono East",risk:"MEDIUM",d:"M425,362 L455,372 L465,452 L435,472 L395,462 L355,452 L345,372 Z"},
  ];

  const SF={CRITICAL:"rgba(232,58,58,0.12)",HIGH:"rgba(240,112,32,0.10)",MEDIUM:"rgba(245,200,66,0.08)",LOW:"rgba(0,232,122,0.05)"};
  const SS={CRITICAL:"rgba(232,58,58,0.5)",HIGH:"rgba(240,112,32,0.4)",MEDIUM:"rgba(245,200,66,0.3)",LOW:"rgba(0,232,122,0.25)"};

  // On mobile use SVG map, on desktop use Leaflet
  // Desktop ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â full Leaflet satellite map
  const mapRef=useRef(null);
  return(
    <div style={{position:"relative",width:"100%",height:"100%",background:BG}}>
      <style>{`
        .qgif-tooltip{background:#08162A!important;border:1px solid rgba(0,200,240,0.4)!important;color:#D8E8FF!important;font-family:'Segoe UI',Arial,sans-serif!important;font-size:11px!important;padding:6px 10px!important;border-radius:6px!important;}
        .leaflet-container{background:#030A14!important;}
        .leaflet-control-attribution{background:rgba(8,22,42,0.85)!important;color:#4A6880!important;font-size:9px!important;}
        .leaflet-control-attribution a{color:#00C8F0!important;}
        .leaflet-control-zoom a{background:#08162A!important;color:#00C8F0!important;border-color:rgba(0,200,240,0.2)!important;}
      `}</style>

      {/* TOP TOOLBAR */}
      <div style={{position:"absolute",top:0,left:0,right:0,zIndex:1000,background:"rgba(3,10,20,.95)",borderBottom:"1px solid rgba(0,200,240,0.1)",padding:"6px 10px",display:"flex",gap:6,alignItems:"center"}}>
        <div style={{display:"flex",gap:0,flex:1,minWidth:0}}>
          <input value={searchQuery} onChange={e=>setSearchQuery(e.target.value)}
            onKeyDown={e=>{if(e.key==="Enter"){const q=searchQuery.toLowerCase();const town=GHANA_TOWNS.find(t=>t.name.toLowerCase().includes(q));const reg=Object.entries(REGION_COORDS).find(([k])=>k.toLowerCase().includes(q));if(town){setMapCenter([town.lat,town.lng,13]);onCoordClick(town.lat,town.lng,town.name);}else if(reg){setMapCenter([reg[1].lat,reg[1].lng,9]);onRegionClick(reg[0]);}}}}
            placeholder="Search any town or region..."
            style={{flex:1,background:P2,border:"1px solid rgba(0,200,240,0.2)",borderRight:"none",borderRadius:"6px 0 0 6px",padding:"6px 10px",color:TEXT,fontSize:12,outline:"none",fontFamily:FB}}/>
          <button onClick={()=>{const q=searchQuery.toLowerCase();const town=GHANA_TOWNS.find(t=>t.name.toLowerCase().includes(q));const reg=Object.entries(REGION_COORDS).find(([k])=>k.toLowerCase().includes(q));if(town){setMapCenter([town.lat,town.lng,13]);onCoordClick(town.lat,town.lng,town.name);}else if(reg){setMapCenter([reg[1].lat,reg[1].lng,9]);onRegionClick(reg[0]);}}}
            style={{background:CYAN,border:"none",borderRadius:"0 6px 6px 0",padding:"6px 12px",color:BG,fontSize:12,fontWeight:700,cursor:"pointer"}}>Go</button>
        </div>
        <div style={{fontFamily:FM,fontSize:10,color:CYAN,whiteSpace:"nowrap"}}>{activeRegion||clickedCoord||"Click map"}</div>
      </div>

      {/* LIVE SATELLITE STATUS */}
      {(satLoading||satData)&&(
        <div style={{position:"absolute",top:48,left:12,zIndex:1000,background:"rgba(8,22,42,0.96)",border:`1px solid ${satData?.earth_engine_status?.includes("CONNECTED")?GREEN:BORDER}`,borderRadius:8,padding:"8px 12px",maxWidth:260}}>
          {satLoading&&<div style={{fontFamily:FM,fontSize:9,color:AMBER,display:"flex",alignItems:"center",gap:6}}><span style={{width:6,height:6,borderRadius:"50%",background:AMBER,display:"inline-block",animation:"blink 1s infinite"}}/>Querying Earth Engine...</div>}
          {!satLoading&&satData&&satData.earth_engine_status?.includes("CONNECTED")&&(
            <div>
              <div style={{fontFamily:FM,fontSize:9,color:GREEN,marginBottom:5,display:"flex",alignItems:"center",gap:5}}><span style={{width:5,height:5,borderRadius:"50%",background:GREEN,display:"inline-block"}}/>LIVE SENTINEL-2 Ãƒâ€šÃ‚Â· {satData.satellite_date}</div>
              <div style={{display:"flex",gap:10}}>
                <div><div style={{fontFamily:FM,fontSize:8,color:MUTED}}>NDVI</div><div style={{fontFamily:"-apple-system,sans-serif",fontSize:12,fontWeight:700,color:satData.ndvi_mean>0.5?GREEN:AMBER}}>{satData.ndvi_mean}</div></div>
                <div><div style={{fontFamily:FM,fontSize:8,color:MUTED}}>DEGRADATION</div><div style={{fontFamily:"-apple-system,sans-serif",fontSize:12,fontWeight:700,color:satData.degradation_gap>0.25?RED:GREEN}}>{satData.degradation_gap}</div></div>
                <div><div style={{fontFamily:FM,fontSize:8,color:MUTED}}>WATER</div><div style={{fontFamily:"-apple-system,sans-serif",fontSize:12,fontWeight:700,color:CYAN}}>{satData.water_fraction_pct}%</div></div>
              </div>
              {satData.degradation_signal?.startsWith("YES")&&<div style={{fontFamily:FM,fontSize:9,color:RED,marginTop:4}}>LAND DEGRADATION DETECTED</div>}
            </div>
          )}
        </div>
      )}

      {/* MAP */}
      <div style={{position:"absolute",top:42,left:0,right:0,bottom:36}}>
        <MapContainer center={[7.9465,-1.0232]} zoom={7} minZoom={6} maxZoom={19} style={{width:"100%",height:"100%"}} zoomControl={true} ref={mapRef}>
          <TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}" attribution="Ãƒâ€šÃ‚Â© Esri, Maxar" maxZoom={19}/>
          <TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}" attribution="" maxZoom={19} opacity={0.8}/>


          {/* =====================================================
              TERRAGUARD AI - AUTOMATIC MINING HOTSPOTS
              Genuine automatic Sentinel-2 mining detections only
          ====================================================== */}
          {showHotspots &&
           (layer?.key === "mining" || layer?.key === "all") &&
           automaticMiningAlerts
            .filter(d =>
              Number.isFinite(Number(d?.lat)) &&
              Number.isFinite(Number(d?.lng))
            )
            .map((d,i)=>{

              const lat = Number(d.lat);
              const lng = Number(d.lng);

              const rawConfidence = Number(
                d?.consensus?.confidence ??
                d?.confidence ??
                d?.mining_probability ??
                d?.score ??
                0
              );

              const confidencePct =
                rawConfidence > 0 && rawConfidence <= 1
                  ? rawConfidence * 100
                  : rawConfidence;

              const hotspotRadius =
                Math.max(6, Math.min(14, 6 + ((confidencePct || 0) / 18)));

              const prediction =
                d?.consensus?.prediction ||
                d?.prediction ||
                "MINING";

              const satelliteDate =
                d?.satellite_date ||
                d?.date ||
                latestSatelliteDate;

              return (
                <React.Fragment
                  key={`terraguard-hotspot-${d?.id || d?.cell_id || i}`}
                >

                  {/* Outer red glow */}
                  <CircleMarker
                    center={[lat,lng]}
                    radius={hotspotRadius + 4}
                    pathOptions={{
                      color:"#ff0000",
                      fillColor:"#ff0000",
                      fillOpacity:0.08,
                      opacity:0.30,
                      weight:1
                    }}
                  />

                  {/* Main mining hotspot */}
                  <CircleMarker
                    center={[lat,lng]}
                    radius={hotspotRadius}
                    pathOptions={{
                      color:"#ff2020",
                      fillColor:"#ff0000",
                      fillOpacity:0.78,
                      opacity:1,
                      weight:3
                    }}
                    eventHandlers={{
                      click:()=>{
                        setMapCenter([lat,lng,14]);

                        if(onCoordClick){
                          onCoordClick(
                            lat,
                            lng,
                            d?.location || "Mining Hotspot"
                          );
                        }
                      }
                    }}
                  >

                    <Tooltip direction="top">
                      <div>
                        <strong>
                          🔴 TerraGuard AI Mining Hotspot
                        </strong>
                        <br/>
                        {confidencePct > 0
                          ? `Confidence: ${confidencePct.toFixed(1)}%`
                          : "Mining detected"}
                      </div>
                    </Tooltip>

                    <Popup>
                      <div style={{
                        minWidth:"220px",
                        fontFamily:"Arial,sans-serif"
                      }}>

                        <div style={{
                          fontWeight:700,
                          fontSize:"15px",
                          color:"#DC2626",
                          marginBottom:"8px"
                        }}>
                          🔴 MINING HOTSPOT
                        </div>

                        <div>
                          <b>Status:</b> {prediction}
                        </div>

                        {confidencePct > 0 && (
                          <div>
                            <b>Confidence:</b>{" "}
                            {confidencePct.toFixed(1)}%
                          </div>
                        )}

                        <div>
                          <b>Latitude:</b> {lat.toFixed(6)}
                        </div>

                        <div>
                          <b>Longitude:</b> {lng.toFixed(6)}
                        </div>

                        <div>
                          <b>Satellite:</b> Sentinel-2
                        </div>

                        <div>
                          <b>Satellite date:</b>{" "}
                          {satelliteDate || "N/A"}
                        </div>

                        {d?.region && (
                          <div>
                            <b>Region:</b> {d.region}
                          </div>
                        )}

                        <div style={{
                          marginTop:"8px",
                          padding:"6px",
                          background:"#fee2e2",
                          borderRadius:"4px",
                          color:"#991b1b",
                          fontWeight:600
                        }}>
                          TerraGuard AI automatic mining alert
                        </div>

                      </div>
                    </Popup>

                  </CircleMarker>

                </React.Fragment>
              );
            })}
          <ClickHandler onMapClick={(lat,lng)=>{
            if(mapRef.current){
              mapRef.current.flyTo(
                [lat,lng],
                16,
                {duration:1.2}
              );
            }

            setMapCenter([lat,lng]);
            onCoordClick(lat,lng,null);
          }}/>
          <FlyToHandler center={mapCenter}/>
          {false&&Object.entries(REGION_COORDS).map(([name,data])=>(
            <Marker key={name} position={[data.lat,data.lng]} icon={makeRegionIcon(data.risk,data.sites,activeRegion===name)} eventHandlers={{click:()=>onRegionClick(name)}}>
              <Tooltip direction="top" className="qgif-tooltip"><b style={{color:getRiskColor(data.risk)}}>{name}</b><br/>Risk: <b>{data.risk}</b> Ãƒâ€šÃ‚Â· Sites: <b>{data.sites}</b><br/>Mercury: <b>{data.mercury} mg/L</b><br/><span style={{color:CYAN,fontSize:10}}>Click for full analysis</span></Tooltip>
            </Marker>
          ))}
          {/* Town labels supplied by basemap - no hardcoded duplicate labels */}
          {false&&showHotspots&&MINING_HOTSPOTS.map((h,i)=>(<Marker key={i} position={[h.lat,h.lng]} icon={makeHotspotIcon(h.severity)} eventHandlers={{click:()=>onCoordClick(h.lat,h.lng,h.name)}}><Tooltip direction="top" className="qgif-hotspot"><b style={{color:RED}}>{h.name}</b><br/>Severity: {h.severity}/10<br/>{h.desc}</Tooltip></Marker>))}

          
          {/* =====================================================
              TERRAGUARD AI - SUSPECTED MINING SIGNALS
              Orange = partial model agreement, needs verification
          ====================================================== */}
          {showHotspots &&
           (Array.isArray(ghanaMonitorCells) ? ghanaMonitorCells : [])
            .filter(cell => {

              const vote = Number(
                cell?.observed_mining_vote_pct ??
                cell?.research_models?.consensus?.mining_vote_pct ??
                cell?.mining_vote_pct ??
                0
              );

              const operational =
                String(cell?.prediction || "").toUpperCase();

              const observed =
                String(
                  cell?.observed_prediction ||
                  cell?.research_models?.consensus?.prediction ||
                  ""
                ).toUpperCase();

              return (
                operational !== "MINING" &&
                observed !== "MINING" &&
                vote >= 25 &&
                vote < 50
              );
            })
            .map((cell,i) => {

              const lat = Number(cell?.lat);
              const lng = Number(cell?.lng);

              if (!Number.isFinite(lat) || !Number.isFinite(lng)) {
                return null;
              }

              const vote = Number(
                cell?.observed_mining_vote_pct ??
                cell?.research_models?.consensus?.mining_vote_pct ??
                cell?.mining_vote_pct ??
                0
              );

              const models =
                Number(
                  cell?.research_models?.consensus?.models_available ??
                  0
                );

              return (
                <CircleMarker
                  key={`suspected-mining-${cell?.site_id || cell?.id || i}`}
                  center={[lat,lng]}
                  radius={4 + Math.min(5, vote / 12)}
                  pathOptions={{
                    color:"#B45309",
                    weight:2,
                    fillColor:"#F59E0B",
                    fillOpacity:0.72,
                    opacity:1
                  }}
                  eventHandlers={{
                    click:()=>{
                      setMapCenter([lat,lng]);
                    }
                  }}
                >

                  <Tooltip direction="top">
                    <div>
                      <strong>
                        🟠 Suspected Mining Signal
                      </strong>
                      <br/>
                      Mining vote: {vote.toFixed(0)}%
                      <br/>
                      Field verification recommended
                    </div>
                  </Tooltip>

                  <Popup>
                    <div style={{
                      minWidth:"230px",
                      fontFamily:"Arial,sans-serif"
                    }}>

                      <div style={{
                        fontWeight:700,
                        fontSize:"15px",
                        color:"#B45309",
                        marginBottom:"8px"
                      }}>
                        🟠 SUSPECTED MINING SIGNAL
                      </div>

                      <div>
                        <b>Region:</b>{" "}
                        {cell?.region || "Unknown"}
                      </div>

                      <div>
                        <b>GPS:</b>{" "}
                        {lat.toFixed(6)}, {lng.toFixed(6)}
                      </div>

                      <div>
                        <b>Mining model vote:</b>{" "}
                        {vote.toFixed(1)}%
                      </div>

                      {models > 0 && (
                        <div>
                          <b>Models evaluated:</b> {models}
                        </div>
                      )}

                      <div>
                        <b>Satellite:</b> Sentinel-2
                      </div>

                      <div>
                        <b>Satellite date:</b>{" "}
                        {cell?.satellite_date || "N/A"}
                      </div>

                      <div>
                        <b>Freshness:</b>{" "}
                        {cell?.freshness_status || "N/A"}
                      </div>

                      <div style={{
                        marginTop:"9px",
                        padding:"7px",
                        background:"#FEF3C7",
                        borderRadius:"5px",
                        color:"#92400E",
                        fontWeight:600
                      }}>
                        Partial AI model agreement.
                        This is not yet a confirmed mining detection.
                        Field or higher-resolution verification recommended.
                      </div>

                    </div>
                  </Popup>

                </CircleMarker>
              );
            })}

          {/* GHANA AUTOMATIC MINING HOTSPOTS */}
          {ghanaMonitorCells
            .filter(cell =>
              String(cell?.prediction || "").toUpperCase() === "MINING" ||
              String(cell?.observed_prediction || "").toUpperCase() === "MINING" ||
              String(cell?.research_models?.consensus?.prediction || "").toUpperCase() === "MINING"
            )
            .map((cell,i)=>{

              const vote=Number(cell.mining_vote_pct||0);
              const isNew=cell.transition==="NEW_MINING";

              const size=
                vote>=80 ? 34 :
                vote>=65 ? 28 :
                vote>=50 ? 23 : 19;

              const coreColor=
                isNew
                  ? "#ff2d2d"
                  : vote>=80
                    ? "#ff3b30"
                    : vote>=65
                      ? "#ff6b35"
                      : "#f59e0b";

              const glow=
                isNew
                  ? 32
                  : vote>=80
                    ? 25
                    : vote>=65
                      ? 20
                      : 15;

              const icon=L.divIcon({
                className:"",
                html:`
                  <div style="
                    width:${size}px;
                    height:${size}px;
                    position:relative;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                  ">

                    <div style="
                      position:absolute;
                      width:${size}px;
                      height:${size}px;
                      border-radius:50%;
                      background:${coreColor};
                      opacity:${isNew ? ".22" : ".16"};
                      box-shadow:
                        0 0 ${glow}px ${coreColor},
                        0 0 ${glow*2}px ${coreColor};
                      ${isNew ? "animation:qgifMiningPulse 1.6s infinite;" : ""}
                    "></div>

                    <div style="
                      position:absolute;
                      width:${Math.max(8,size*.34)}px;
                      height:${Math.max(8,size*.34)}px;
                      border-radius:50%;
                      background:${coreColor};
                      border:1px solid rgba(255,255,255,.85);
                      box-shadow:0 0 12px ${coreColor};
                    "></div>

                  </div>
                `,
                iconSize:[size,size],
                iconAnchor:[size/2,size/2]
              });

              const place=
                [
                  cell.locality,
                  cell.district,
                  cell.region
                ].filter(Boolean).join(", ")
                ||
                cell.full_location
                ||
                cell.location
                ||
                "Detected Ghana location";

              return(
                <Marker
                  key={`ghana-hotspot-${cell.id||i}`}
                  position={[Number(cell.lat),Number(cell.lng)]}
                  icon={icon}
                >
                  <Popup>
                    <div style={{minWidth:220}}>

                      <div style={{
                        fontWeight:800,
                        fontSize:14,
                        marginBottom:7,
                        color:isNew?"#ff2d2d":"#ff6b35"
                      }}>
                        {isNew ? "NEW MINING-LIKE DISTURBANCE" : "ACTIVE MINING HOTSPOT"}
                      </div>

                      <div style={{fontWeight:700,marginBottom:7}}>
                        {place}
                      </div>

                      {cell.district&&(
                        <div>
                          District: <b>{cell.district}</b>
                        </div>
                      )}

                      {cell.region&&(
                        <div>
                          Region: <b>{cell.region}</b>
                        </div>
                      )}

                      <div>
                        Mining vote: <b>{vote}%</b>
                      </div>

                      <div>
                        Transition: <b>{cell.transition||"CURRENT_MINING"}</b>
                      </div>

                      <div>
                        Sentinel-2: <b>{cell.satellite_date||"Unknown"}</b>
                      </div>

                      <div>
                        Coordinates: {Number(cell.lat).toFixed(4)}, {Number(cell.lng).toFixed(4)}
                      </div>

                      <div style={{
                        marginTop:8,
                        fontSize:10,
                        opacity:.75,
                        lineHeight:1.4
                      }}>
                        Satellite surface-disturbance classification.
                        Requires human verification before enforcement use.
                      </div>

                    </div>
                  </Popup>
                </Marker>
              );
            })}
          {automaticMiningAlerts.map((d,i)=>(
            <Marker
              key={`new-mining-${d.lat}-${d.lng}-${i}`}
              position={[d.lat,d.lng]}
              icon={makeHotspotIcon(d.consensus?.mining_vote_pct ?? 0)}
              eventHandlers={{click:()=>onCoordClick(d.lat,d.lng,d.name)}}
            >
              <Tooltip direction="top" className="qgif-hotspot">
                <b style={{color:RED}}>MINING ALERT</b><br/>
                {d.name}<br/>
                GPS: {Number(d.lat).toFixed(5)}, {Number(d.lng).toFixed(5)}<br/>
                Date: {d.date||"Latest Sentinel-2 image"}<br/>
                Consensus: {d.consensus?.mining_vote_pct??0}% MINING<br/>
                MLP probability: {d.mining_probability_pct??"N/A"}%
              </Tooltip>
            </Marker>
          ))}
        
          {/* TRAINED_MINING_MARKERS_START */}
          {TRAINED_MINING_SITES.map((site,i)=>(
            <Marker
              key={`trained-mining-${site.id}-${i}`}
              position={[site.lat,site.lng]}
              icon={makeTrainedMiningIcon()}
              eventHandlers={{
                click:()=>onCoordClick(site.lat,site.lng,site.name)
              }}
            >
              <Tooltip direction="top" className="qgif-hotspot">
                <b style={{color:RED}}>TRAINED MINING SITE</b><br/>
                {site.name}<br/>
                {Number(site.lat).toFixed(4)}, {Number(site.lng).toFixed(4)}
              </Tooltip>
            </Marker>
          ))}
          {/* TRAINED_MINING_MARKERS_END */}

        
            {/* =====================================================
                TERRAGUARD_PERSISTENT_MONITOR_HOTSPOTS
                RED   = fresh mining detection
                AMBER = aging/stale historical mining evidence
               ===================================================== */}

            {showHotspots &&
              (Array.isArray(ghanaMonitorCells) ? ghanaMonitorCells : [])
                .filter(cell => {
                  const prediction =
                    String(
                      cell?.observed_prediction ||
                      cell?.prediction ||
                      ""
                    ).toUpperCase();

                  const freshness =
                    String(
                      cell?.freshness_status ||
                      ""
                    ).toUpperCase();

                  return (
                    prediction === "MINING" &&
                    freshness === "FRESH" &&
                    cell?.alert_eligible !== false
                  );
                })
                .map((cell,i) => {

                  const lat = Number(cell?.lat);
                  const lng = Number(cell?.lng);

                  if (
                    !Number.isFinite(lat) ||
                    !Number.isFinite(lng)
                  ) {
                    return null;
                  }

                  const vote = Number(
                    cell?.observed_mining_vote_pct ??
                    cell?.mining_vote_pct ??
                    cell?.research_models?.consensus?.mining_vote_pct ??
                    0
                  );

                  const satelliteDate =
                    cell?.satellite_date ||
                    "Unknown";

                  return (
                    <React.Fragment
                      key={`fresh-monitor-mining-${cell?.site_id || cell?.id || `${lat}-${lng}`}-${i}`}
                    >

                      <CircleMarker
                        center={[lat,lng]}
                        radius={8 + Math.min(4,vote/30)}
                        pathOptions={{
                          color:"#FF0000",
                          fillColor:"#FF0000",
                          fillOpacity:0.10,
                          opacity:0.32,
                          weight:1
                        }}
                      />

                      <CircleMarker
                        center={[lat,lng]}
                        radius={5 + Math.min(4,vote/25)}
                        pathOptions={{
                          color:"#D90000",
                          fillColor:"#FF2020",
                          fillOpacity:0.82,
                          opacity:1,
                          weight:2
                        }}
                        eventHandlers={{
                          click:()=>{
                            setMapCenter([lat,lng,14]);

                            if(onCoordClick){
                              onCoordClick(
                                lat,
                                lng,
                                cell?.location ||
                                cell?.name ||
                                "Fresh Mining Detection"
                              );
                            }
                          }
                        }}
                      >

                        <Tooltip direction="top">
                          <div>
                            <strong>
                              ?? Fresh Mining Detection
                            </strong>
                            <br/>
                            Mining vote: {vote.toFixed(0)}%
                            <br/>
                            Satellite: {satelliteDate}
                          </div>
                        </Tooltip>

                        <Popup>
                          <div style={{
                            minWidth:"230px",
                            fontFamily:"Arial,sans-serif"
                          }}>

                            <div style={{
                              fontWeight:700,
                              fontSize:"15px",
                              color:"#D90000",
                              marginBottom:"8px"
                            }}>
                              ?? FRESH MINING DETECTION
                            </div>

                            <div>
                              <strong>Mining vote:</strong>{" "}
                              {vote.toFixed(0)}%
                            </div>

                            <div>
                              <strong>Satellite:</strong>{" "}
                              {satelliteDate}
                            </div>

                            <div>
                              <strong>Freshness:</strong>{" "}
                              FRESH
                            </div>

                            <div style={{
                              marginTop:"8px",
                              fontSize:"11px"
                            }}>
                              Current TerraGuard AI model detection
                              from fresh satellite imagery.
                            </div>

                          </div>
                        </Popup>

                      </CircleMarker>

                    </React.Fragment>
                  );
                })}


            {showHotspots &&
              (Array.isArray(ghanaMonitorCells) ? ghanaMonitorCells : [])
                .filter(cell => {

                  const prediction =
                    String(
                      cell?.observed_prediction ||
                      cell?.prediction ||
                      ""
                    ).toUpperCase();

                  const freshness =
                    String(
                      cell?.freshness_status ||
                      ""
                    ).toUpperCase();

                  return (
                    prediction === "MINING" &&
                    (
                      freshness === "AGING" ||
                      freshness === "STALE"
                    )
                  );
                })
                .map((cell,i) => {

                  const lat = Number(cell?.lat);
                  const lng = Number(cell?.lng);

                  if (
                    !Number.isFinite(lat) ||
                    !Number.isFinite(lng)
                  ) {
                    return null;
                  }

                  const vote = Number(
                    cell?.observed_mining_vote_pct ??
                    cell?.mining_vote_pct ??
                    cell?.research_models?.consensus?.mining_vote_pct ??
                    0
                  );

                  const freshness =
                    String(
                      cell?.freshness_status ||
                      "STALE"
                    ).toUpperCase();

                  const satelliteDate =
                    cell?.satellite_date ||
                    "Unknown";

                  return (
                    <CircleMarker
                      key={`historical-monitor-mining-${cell?.site_id || cell?.id || `${lat}-${lng}`}-${i}`}
                      center={[lat,lng]}
                      radius={5 + Math.min(4,vote/25)}
                      pathOptions={{
                        color:"#7C4A03",
                        fillColor:"#C58B00",
                        fillOpacity:0.70,
                        opacity:0.95,
                        weight:2
                      }}
                      eventHandlers={{
                        click:()=>{
                          setMapCenter([lat,lng,14]);
                        }
                      }}
                    >

                      <Tooltip direction="top">
                        <div>
                          <strong>
                            ?? Historical Mining Evidence
                          </strong>
                          <br/>
                          Mining vote: {vote.toFixed(0)}%
                          <br/>
                          Satellite: {satelliteDate}
                          <br/>
                          Status: {freshness}
                        </div>
                      </Tooltip>

                      <Popup>
                        <div style={{
                          minWidth:"235px",
                          fontFamily:"Arial,sans-serif"
                        }}>

                          <div style={{
                            fontWeight:700,
                            fontSize:"15px",
                            color:"#7C4A03",
                            marginBottom:"8px"
                          }}>
                            ?? HISTORICAL MINING EVIDENCE
                          </div>

                          <div>
                            <strong>Mining vote:</strong>{" "}
                            {vote.toFixed(0)}%
                          </div>

                          <div>
                            <strong>Satellite:</strong>{" "}
                            {satelliteDate}
                          </div>

                          <div>
                            <strong>Freshness:</strong>{" "}
                            {freshness}
                          </div>

                          <div style={{
                            marginTop:"8px",
                            fontSize:"11px"
                          }}>
                            Mining evidence was detected, but the
                            satellite acquisition is not fresh enough
                            to issue a current operational mining alert.
                          </div>

                        </div>
                      </Popup>

                    </CircleMarker>
                  );
                })}

</MapContainer>
      </div>

      {/* LEGEND */}
      <div style={{position:"absolute",bottom:42,right:12,zIndex:1000,background:"rgba(8,22,42,.96)",border:"1px solid rgba(0,200,240,0.1)",borderRadius:8,padding:"10px 14px"}}>
        <div style={{fontFamily:FM,fontSize:8,color:MUTED,marginBottom:8,letterSpacing:".08em"}}>SATELLITE ALERT</div>
        {[[RED,"Mining Alert"]].map(([col,l])=>(
          <div key={l} style={{display:"flex",alignItems:"center",gap:7,fontSize:10,fontFamily:"-apple-system,sans-serif",color:TEXT2,marginBottom:5}}>
            <div style={{width:8,height:8,borderRadius:"50%",background:col,boxShadow:`0 0 5px ${col}`}}/>{l}
          </div>
        ))}
        <div style={{fontFamily:FM,fontSize:8,color:MUTED,marginTop:7}}>Red marker = new mining-like disturbance alert</div>
      </div>

      {/* STATUS BAR */}
      <div style={{position:"absolute",bottom:0,left:0,right:0,height:36,display:"flex",alignItems:"center",justifyContent:"space-between",padding:"0 16px",background:"rgba(3,10,20,.95)",borderTop:"1px solid rgba(0,200,240,0.1)",zIndex:1000}}>
        <div style={{display:"flex",gap:16}}>
          {[
            ["Satellite","Sentinel-2",CYAN],
            ["Latest",latestSatelliteDate,CYAN],
            ["Mining Alerts",`${automaticMiningAlerts.length} automatic`,RED]
          ].map(([k,v,col])=>(
            <div key={k} style={{fontFamily:FM,fontSize:9,color:MUTED}}>{k} <span style={{color:col}}>{v}</span></div>
          ))}
        </div>
        <div style={{fontFamily:FM,fontSize:9,color:MUTED}}>Sentinel-2 automatic mining surveillance active</div>
      </div>
    </div>
  );
}

function QuantumTab({activeRegion,setActiveRegion,qData,qLoading,qType,setQType,runQuantum}){
  return(
    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>
      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Quantum-Inspired Optimizer Engine</div>
      <div style={{display:"flex",gap:8,marginBottom:14,flexWrap:"wrap"}}>
        {[{key:"land",label:"Land Allocation Optimizer"},{key:"route",label:"Enforcement Route Optimizer"}].map(q=>(
          <button key={q.key} onClick={()=>{setQType(q.key);if(activeRegion)runQuantum(activeRegion,q.key);}}
            style={{padding:"8px 16px",borderRadius:8,border:`1px solid ${qType===q.key?CYAN:BORDER}`,background:qType===q.key?`${CYAN}14`:"transparent",color:qType===q.key?CYAN:MUTED,cursor:"pointer",fontSize:13,fontFamily:FB}}>{q.label}</button>
        ))}
      </div>
      <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:20}}>
        {REGIONS.slice(0,6).map(r=>(
          <button key={r.name} onClick={()=>{setActiveRegion(r.name);runQuantum(r.name,qType);}} style={{padding:"5px 12px",borderRadius:6,border:`1px solid ${activeRegion===r.name?CYAN:BORDER2}`,background:activeRegion===r.name?`${CYAN}10`:"transparent",color:activeRegion===r.name?CYAN:MUTED,cursor:"pointer",fontSize:12,fontFamily:FB}}>{r.name}</button>
        ))}
      </div>
      {!activeRegion&&!qData&&<div style={{textAlign:"center",padding:"60px 20px"}}><div style={{fontSize:52,opacity:.12}}>Q</div><div style={{fontFamily:FH,fontSize:16,color:"rgba(216,232,255,.22)",fontWeight:"normal",marginTop:12}}>Select a region above</div></div>}
      {qLoading&&<Spinner label="Running quantum algorithm..."/>}
      {!qLoading&&qData&&!qData._error&&(
        <div>
          <Card>
            <div style={{display:"flex",gap:8,flexWrap:"wrap",marginBottom:12}}>
              <Tag label={qData.algorithm} color={CYAN}/>
              {qData.qubits&&<Tag label={`${qData.qubits} qubits`} color={PURPLE}/>}
              {qData.iterations&&<Tag label={`${qData.iterations} iterations`} color={GREEN}/>}
            </div>
            <InfoBox label="ALGORITHM" value={qData.explanation}/>
          </Card>
          {qType==="land"&&qData.optimalAllocation&&(
            <Card>
              {qData.optimalAllocation.map((item,i)=>{
                const cols=[CYAN,GREEN,RED,AMBER,PURPLE];
                return(
                  <div key={i} style={{marginBottom:14}}>
                    <div style={{display:"flex",justifyContent:"space-between",marginBottom:6}}>
                      <span style={{fontFamily:FB,fontSize:13,color:TEXT}}>{item.type}</span>
                      <span style={{fontFamily:FB,fontSize:18,fontWeight:700,color:cols[i]}}>{item.percentage}%</span>
                    </div>
                    <div style={{height:8,background:"rgba(255,255,255,.05)",borderRadius:4,overflow:"hidden"}}>
                      <div style={{height:"100%",width:`${item.percentage}%`,background:cols[i],borderRadius:4}}/>
                    </div>
                  </div>
                );
              })}
              <InfoBox label="QUANTUM SPEEDUP" value={qData.quantumSpeedup} color={GREEN}/>
            </Card>
          )}
          {qType==="route"&&qData.optimizedRoute&&(
            <Card>
              <MetricGrid items={[["Distance",`${qData.totalDistance} km`,CYAN],["Saved",`${qData.distanceSaved} km`,GREEN],["Time",qData.estimatedTime,AMBER]]}/>
              {qData.optimizedRoute.map((stop,i)=>(
                <div key={i} style={{display:"flex",gap:12,padding:"10px 12px",background:P2,borderRadius:8,marginBottom:8}}>
                  <div style={{width:26,height:26,borderRadius:"50%",flexShrink:0,background:`${stop.severity>=9?RED:AMBER}18`,border:`1px solid ${stop.severity>=9?RED:AMBER}`,display:"flex",alignItems:"center",justifyContent:"center",fontFamily:FB,fontSize:12,fontWeight:700,color:stop.severity>=9?RED:AMBER}}>{stop.order}</div>
                  <div style={{flex:1}}>
                    <div style={{display:"flex",justifyContent:"space-between",marginBottom:3}}>
                      <span style={{fontFamily:FB,fontSize:13,color:TEXT}}>{stop.siteName}</span>
                      <Tag label={stop.action} color={stop.action==="ARREST & SEIZE"?RED:AMBER}/>
                    </div>
                    <div style={{fontFamily:FM,fontSize:10,color:MUTED}}>{stop.coordinates} Ãƒâ€šÃ‚Â· Severity {stop.severity}/10</div>
                  </div>
                </div>
              ))}
            </Card>
          )}
        </div>
      )}
    </div>
  );
}

function ScenarioTab({scRegion,setScRegion,scScenario,setScScenario,scIntensity,setScIntensity,scData,scLoading,runScenario}){
  return(
    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>
      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Scenario Simulator</div>
      <Card>
        <Label text="SELECT REGION"/>
        <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:16}}>
          {REGIONS.map(r=>(<button key={r.name} onClick={()=>setScRegion(r.name)} style={{padding:"5px 12px",borderRadius:6,border:`1px solid ${scRegion===r.name?CYAN:BORDER2}`,background:scRegion===r.name?`${CYAN}10`:"transparent",color:scRegion===r.name?CYAN:MUTED,cursor:"pointer",fontSize:12,fontFamily:FB}}>{r.name}</button>))}
        </div>
        <Label text="SELECT SCENARIO"/>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,marginBottom:16}}>
          {SCENARIOS.map(s=>(<button key={s.key} onClick={()=>setScScenario(s.key)} style={{padding:"12px 14px",borderRadius:8,border:`1px solid ${scScenario===s.key?CYAN:BORDER}`,background:scScenario===s.key?`${CYAN}10`:P2,cursor:"pointer",textAlign:"left"}}><div style={{fontSize:20,marginBottom:6}}>{s.icon}</div><div style={{fontFamily:FB,fontSize:13,fontWeight:600,color:TEXT,marginBottom:3}}>{s.label}</div><div style={{fontFamily:FB,fontSize:11,color:MUTED,lineHeight:1.5}}>{s.desc}</div></button>))}
        </div>
        <Label text={`INTENSITY ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${scIntensity}%`}/>
        <input type="range" min={10} max={100} value={scIntensity} onChange={e=>setScIntensity(Number(e.target.value))} style={{width:"100%",marginBottom:16,accentColor:CYAN}}/>
        <button onClick={runScenario} disabled={scLoading} style={{width:"100%",padding:"12px",borderRadius:8,border:"none",background:`linear-gradient(135deg,${CYAN},#0099BB)`,color:BG,fontSize:14,fontFamily:FB,fontWeight:600,cursor:"pointer",opacity:scLoading?.7:1}}>{scLoading?"Simulating...":"Run Scenario Simulation"}</button>
      </Card>
      {scLoading&&<Spinner label="Running scenario..."/>}
      {!scLoading&&scData&&!scData._error&&(
        <div>
          <Card>
            <div style={{display:"flex",gap:10,alignItems:"center",marginBottom:12}}>
              <span style={{fontSize:26}}>{scData.icon}</span>
              <div><div style={{fontFamily:FH,fontSize:17,color:TEXT,fontWeight:"normal"}}>{scData.scenario}</div><div style={{fontFamily:FB,fontSize:12,color:MUTED}}>{scData.description}</div></div>
            </div>
            <InfoBox label="SUMMARY" value={scData.summary}/>
          </Card>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,marginBottom:14}}>
            {[["TOTAL IMPACT",scData.totalEconomicImpact,CYAN],["PEOPLE",scData.peoplAtRisk,GREEN]].map(([l,v,col])=>(
              <div key={l} style={{background:PANEL,border:`1px solid ${BORDER}`,borderRadius:10,padding:"14px 16px"}}><Label text={l}/><div style={{fontFamily:FB,fontSize:13,fontWeight:700,color:col}}>{v}</div></div>
            ))}
          </div>
          <Label text="OUTCOME ACROSS ALL DIMENSIONS"/>
          {(scData.outcomes||[]).map((o,i)=>{
            const ic=IMP_C[o.impact]||CYAN;
            return(
              <div key={i} style={{background:PANEL,border:`1px solid ${BORDER}`,borderRadius:10,padding:"14px 16px",marginBottom:12}}>
                <div style={{display:"flex",justifyContent:"space-between",marginBottom:8}}>
                  <div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT}}>{o.dimension}</div>
                    <div style={{display:"flex",gap:8,alignItems:"center",flexWrap:"wrap",marginTop:4}}>
                      <span style={{fontFamily:FM,fontSize:10,color:MUTED}}>{o.current}</span>
                      <span style={{fontFamily:FM,fontSize:10,color:MUTED}}>ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢</span>
                      <span style={{fontFamily:FM,fontSize:10,color:ic,fontWeight:600}}>{o.projected}</span>
                    </div>
                  </div>
                  <Tag label={o.impact} color={ic}/>
                </div>
                <div style={{fontFamily:FB,fontSize:13,color:TEXT,lineHeight:1.7,padding:"9px 12px",background:P2,borderRadius:7,borderLeft:`3px solid ${ic}35`}}>{o.detail}</div>
              </div>
            );
          })}
          <div style={{background:`${PURPLE}0a`,border:`1px solid ${PURPLE}22`,borderRadius:10,padding:"14px 16px",marginBottom:20}}>
            <Label text="RECOMMENDATION" color={PURPLE}/>
            <div style={{fontFamily:FB,fontSize:13,color:TEXT,lineHeight:1.8}}>{scData.recommendation}</div>
          </div>
        </div>
      )}
    </div>
  );
}

function RiskTab({activeRegion,setActiveRegion,riskData,riskLoading,runRisk}){
  return(
    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>
      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Quantum Risk Matrix</div>
      <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:20}}>
        {REGIONS.map(r=>(<button key={r.name} onClick={()=>{setActiveRegion(r.name);runRisk(r.name);}} style={{padding:"5px 12px",borderRadius:6,border:`1px solid ${activeRegion===r.name?CYAN:BORDER2}`,background:activeRegion===r.name?`${CYAN}10`:"transparent",color:activeRegion===r.name?CYAN:MUTED,cursor:"pointer",fontSize:12,fontFamily:FB}}>{r.name}</button>))}
      </div>
      {!riskData&&!riskLoading&&<div style={{textAlign:"center",padding:"60px 20px"}}><div style={{fontSize:52,opacity:.12}}></div><div style={{fontFamily:FH,fontSize:16,color:"rgba(216,232,255,.22)",fontWeight:"normal",marginTop:12}}>Select a region</div></div>}
      {riskLoading&&<Spinner label="Running quantum risk scorer..."/>}
      {!riskLoading&&riskData&&!riskData._error&&(
        <div>
          <Card color={(SEV_C[riskData.riskLevel]||BORDER)+"44"}>
            <div style={{display:"flex",justifyContent:"space-between"}}>
              <div>
                <Label text={`QUANTUM RISK ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${(riskData.region||"").toUpperCase()}`}/>
                <div style={{fontFamily:FH,fontSize:52,color:SEV_C[riskData.riskLevel]||AMBER,lineHeight:1,fontWeight:"normal"}}>{riskData.overallScore}</div>
                <div style={{fontFamily:FB,fontSize:12,color:MUTED,marginTop:4}}>{riskData.quantumCorrection}</div>
              </div>
              <Tag label={riskData.riskLevel} color={SEV_C[riskData.riskLevel]} bg={SEV_BG[riskData.riskLevel]}/>
            </div>
          </Card>
          <Card>
            <Label text="RISK INDICATORS ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â CALCULATED FROM REAL MODELS"/>
            {riskData.indicators?.map((ind,i)=>{
              const bc=ind.score>75?RED:ind.score>50?AMBER:ind.score>25?"#F5C842":GREEN;
              return(
                <div key={i} style={{marginBottom:14}}>
                  <div style={{display:"flex",justifyContent:"space-between",marginBottom:5}}>
                    <span style={{fontFamily:FB,fontSize:13,color:TEXT}}>{ind.name}</span>
                    <span style={{fontFamily:FB,fontSize:17,fontWeight:700,color:bc}}>{ind.score}</span>
                  </div>
                  <div style={{height:6,background:"rgba(255,255,255,.04)",borderRadius:3,overflow:"hidden"}}>
                    <div style={{height:"100%",width:`${ind.score}%`,background:bc,borderRadius:3}}/>
                  </div>
                </div>
              );
            })}
          </Card>
          <Card color={PURPLE+"33"}>
            <Label text="EXPLANATION" color={PURPLE}/>
            <div style={{fontFamily:FB,fontSize:13,color:TEXT,lineHeight:1.75}}>{riskData.explanation}</div>
          </Card>
        </div>
      )}
    </div>
  );
}

function DiseaseTab({activeRegion,setActiveRegion,diseaseData,diseaseLoading,runDisease}){
  return(
    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>
      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Disease Risk Engine</div>
      <p style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.7,marginBottom:16}}>Six real mathematical models running simultaneously. Every number calculated from environmental measurements.</p>
      <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:20}}>
        {REGIONS.map(r=>(<button key={r.name} onClick={()=>{setActiveRegion(r.name);runDisease(r.name);}} style={{padding:"5px 12px",borderRadius:6,border:`1px solid ${activeRegion===r.name?CYAN:BORDER2}`,background:activeRegion===r.name?`${CYAN}10`:"transparent",color:activeRegion===r.name?CYAN:MUTED,cursor:"pointer",fontSize:12,fontFamily:FB}}>{r.name}</button>))}
      </div>
      {!activeRegion&&!diseaseData&&<div style={{textAlign:"center",padding:"60px 20px"}}><div style={{fontSize:52,opacity:.12}}></div><div style={{fontFamily:FH,fontSize:16,color:"rgba(216,232,255,.22)",fontWeight:"normal",marginTop:12}}>Select a region to run all 6 models</div></div>}
      {diseaseLoading&&<Spinner label="Running 6 prediction models simultaneously..."/>}
      {!diseaseLoading&&diseaseData&&!diseaseData._error&&(
        <div>
          <Card color={(SEV_C[diseaseData.threat_level]||BORDER)+"44"}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:12}}>
              <div>
                <Label text={`OVERALL THREAT ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â ${(diseaseData.region||"").toUpperCase()}`}/>
                <div style={{fontFamily:FH,fontSize:52,color:SEV_C[diseaseData.threat_level]||AMBER,lineHeight:1,fontWeight:"normal"}}>{diseaseData.overall_threat_score}</div>
              </div>
              <Tag label={diseaseData.threat_level} color={SEV_C[diseaseData.threat_level]} bg={SEV_BG[diseaseData.threat_level]}/>
            </div>
          </Card>
          {diseaseData.predictions?.waterborne_disease&&(
            <Card color={RED+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#0EA5E9",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Waterborne Disease</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>Poisson Transmission Model</div></div></div>
              <MetricGrid items={[["OUTBREAK PROBABILITY",`${diseaseData.predictions.waterborne_disease.probability_pct}%`,RED,diseaseData.predictions.waterborne_disease.disease],["CASES/WEEK",diseaseData.predictions.waterborne_disease.expected_cases_week1?.toLocaleString(),AMBER],["DAYS TO OUTBREAK",diseaseData.predictions.waterborne_disease.days_to_outbreak,RED]]}/><div style={{marginTop:12,padding:12,border:`1px solid ${CYAN}33`,borderRadius:8,background:`${CYAN}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:CYAN,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> turbidity, mercury, arsenic, sanitation coverage, population density and rainfall.</div>
  <div><b style={{color:TEXT}}>Method:</b> TerraGuard AI combines contamination factors into a weighted contamination index, calculates a Poisson rate ÃŽÂ», then estimates the 30-day outbreak probability.</div>
  <div style={{color:CYAN,marginTop:4}}>P = 100 Ãƒâ€” (1 Ã¢Ë†â€™ e^(Ã¢Ë†â€™ÃŽÂ» Ãƒâ€” 30))</div>
  <div>Cases/week = contamination index Ãƒâ€” population Ãƒâ€” 0.002 Ãƒâ€” (1 + 7ÃŽÂ»).</div>
</div>
            </Card>
          )}
          {diseaseData.predictions?.mercury_neurological&&(
            <Card color={PURPLE+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#8B5CF6",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Mercury Neurological Risk</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>WHO Bioaccumulation Model</div></div></div>
              <MetricGrid items={[["FISH MERCURY",`${diseaseData.predictions.mercury_neurological.fish_mercury_mgkg} mg/kg`,RED],["CHILDREN AT RISK",diseaseData.predictions.mercury_neurological.children_at_risk?.toLocaleString(),RED],["CHILD EXPOSURE",`${diseaseData.predictions.mercury_neurological.child_exposure_ratio}x`,RED]]}/>
              <InfoBox label="SEVERITY" value={diseaseData.predictions.mercury_neurological.severity} color={RED}/><div style={{marginTop:12,padding:12,border:`1px solid ${PURPLE}33`,borderRadius:8,background:`${PURPLE}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:PURPLE,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> modelled mercury concentration, children under 12 and fishing-community exposure.</div>
  <div><b style={{color:TEXT}}>Method:</b> water-mercury input is converted to a fish-mercury exposure proxy, daily intake is estimated and a logistic exposure-risk function is applied.</div>
  <div style={{color:PURPLE,marginTop:4}}>Child risk = 1 / (1 + e^(Ã¢Ë†â€™2 Ãƒâ€” (exposure ratio Ã¢Ë†â€™ 1)))</div>
  <div>Children at risk = children under 12 Ãƒâ€” 0.15 Ãƒâ€” child-risk probability.</div>
  <div style={{marginTop:4,color:AMBER}}>Modelled exposure proxy Ã¢â‚¬â€ field and laboratory confirmation required.</div>
</div>
            </Card>
          )}
          {diseaseData.predictions?.pandemic_emergence&&(
            <Card color={AMBER+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#EF4444",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Pandemic Emergence</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>EcoHealth Spillover Model</div></div></div>
              <MetricGrid items={[["SPILLOVER PROBABILITY",`${diseaseData.predictions.pandemic_emergence.spillover_probability_12m}%`,AMBER],["EPIDEMIC RISK",`${diseaseData.predictions.pandemic_emergence.epidemic_amplification_prob}%`,RED],["PATHOGEN TYPE",diseaseData.predictions.pandemic_emergence.pathogen_type?.split(" ")[0],AMBER]]}/>
              <InfoBox label="LEAD TIME" value={diseaseData.predictions.pandemic_emergence.lead_time_advantage} color={GREEN}/><div style={{marginTop:12,padding:12,border:`1px solid ${AMBER}33`,borderRadius:8,background:`${AMBER}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:AMBER,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> forest cover, deforestation rate, population density and sanitation.</div>
  <div><b style={{color:TEXT}}>Method:</b> forest loss and deforestation estimate wildlife-human interface pressure. Population pressure then modifies the annual spillover rate.</div>
  <div style={{color:AMBER,marginTop:4}}>Spillover P = 100 Ãƒâ€” (1 Ã¢Ë†â€™ e^(Ã¢Ë†â€™annual spillover rate))</div>
  <div>Epidemic risk further adjusts spillover probability using sanitation and population-density amplification.</div>
</div>
            </Card>
          )}
          {diseaseData.predictions?.food_security&&(
            <Card color={GREEN+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#F59E0B",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Food Security</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>IPC / FEWS NET Framework</div></div></div>
              <MetricGrid items={[["CROP STRESS",diseaseData.predictions.food_security.crop_stress_index,AMBER],["YIELD LOSS",`${diseaseData.predictions.food_security.yield_reduction_pct}%`,RED],["PEOPLE AT RISK",diseaseData.predictions.food_security.people_at_risk?.toLocaleString(),AMBER]]}/><div style={{marginTop:12,padding:12,border:`1px solid ${GREEN}33`,borderRadius:8,background:`${GREEN}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:GREEN,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> rainfall, arsenic contamination, sanitation and regional population.</div>
  <div><b style={{color:TEXT}}>Method:</b> rainfall adequacy and contamination stress form the crop-stress index.</div>
  <div style={{color:GREEN,marginTop:4}}>Yield loss = min(crop stressÃ‚Â² Ãƒâ€” 85, 85)%</div>
  <div>People at risk = 42% agricultural population Ãƒâ€” calculated food-insecurity probability.</div>
</div>
            </Card>
          )}
          {diseaseData.predictions?.ecosystem_tipping_point&&(
            <Card color={GREEN+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#10B981",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Ecosystem Tipping Point</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>Scheffer Critical Transition Theory</div></div></div>
              <MetricGrid items={[["RESILIENCE",diseaseData.predictions.ecosystem_tipping_point.resilience_index,GREEN],["YEARS LEFT",diseaseData.predictions.ecosystem_tipping_point.years_to_tipping_point,RED],["SERVICES VALUE",diseaseData.predictions.ecosystem_tipping_point.ecosystem_services_value,CYAN]]}/>
              <InfoBox label="INTERVENTION WINDOW" value={diseaseData.predictions.ecosystem_tipping_point.intervention_window} color={RED}/><div style={{marginTop:12,padding:12,border:`1px solid ${GREEN}33`,borderRadius:8,background:`${GREEN}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:GREEN,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> forest cover and annual deforestation rate.</div>
  <div><b style={{color:TEXT}}>Resilience:</b> (forest state Ã¢Ë†â€™ 0.30) / 0.70, limited to a minimum of zero.</div>
  <div style={{color:GREEN,marginTop:4}}>Years to threshold = (forest state Ã¢Ë†â€™ 0.15) / degradation velocity</div>
  <div>The programmed ecological collapse threshold is 15% forest state. This is a model projection, not a guaranteed collapse date.</div>
</div>
            </Card>
          )}
          {diseaseData.predictions?.conflict&&(
            <Card color={AMBER+"33"}>
              <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:10}}><div style={{width:3,height:36,background:"#EAB308",borderRadius:2,flexShrink:0}}></div><div><div style={{fontFamily:FB,fontSize:14,fontWeight:600,color:TEXT,letterSpacing:"-.01em"}}>Conflict Prediction</div><div style={{fontFamily:FB,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginTop:2}}>PRIO Water-Conflict Model</div></div></div>
              <MetricGrid items={[["CONFLICT PROBABILITY",`${diseaseData.predictions.conflict.conflict_probability_pct}%`,AMBER],["FLASHPOINTS",diseaseData.predictions.conflict.flashpoint_communities,RED],["MONTHS TO ESCALATION",diseaseData.predictions.conflict.months_to_escalation,AMBER]]}/><div style={{marginTop:12,padding:12,border:`1px solid ${AMBER}33`,borderRadius:8,background:`${AMBER}07`,fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.6}}>
  <div style={{color:AMBER,fontWeight:700,marginBottom:5}}>HOW THIS RESULT WAS DERIVED</div>
  <div><b style={{color:TEXT}}>Inputs:</b> water-quality stress, water-access stress, mining pressure and population pressure.</div>
  <div style={{color:AMBER,marginTop:4}}>Conflict index = 0.35(WQ) + 0.25(WA) + 0.25(M) + 0.15(P)</div>
  <div>Probability = 100 / (1 + e^(Ã¢Ë†â€™6 Ãƒâ€” (conflict index Ã¢Ë†â€™ 0.5))).</div>
  <div>Months to escalation = max(2, round(18 Ãƒâ€” (1 Ã¢Ë†â€™ conflict index))).</div>
  <div style={{marginTop:4}}>This represents a modelled conflict-risk projection, not a prediction that conflict will definitely occur.</div>
</div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}

function LawyerTab({lawyerData,lawyerLoading,runLawyer}){
  const [form,setForm]=useState({region:"Western Region",communityName:"",reporterName:"",incidentType:"water_contamination",incidentDescription:""});
  const update=(k,v)=>setForm(f=>({...f,[k]:v}));
  return(
    <div style={{width:"100%",height:"100%",overflowY:"scroll",padding:20,background:BG}}>
      <div style={{fontFamily:FH,fontSize:20,marginBottom:6,color:TEXT,fontWeight:"normal"}}>Digital Lawyer ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Community Evidence Generator</div>
      <p style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.7,marginBottom:16}}>Affected communities get automatic court-ready evidence packages from satellite data. Free. Instant. No lawyer needed.</p>
      <Card>
        <Label text="COMMUNITY REPORT"/>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,marginBottom:12}}>
          <div>
            <Label text="REGION"/>
            <select value={form.region} onChange={e=>update("region",e.target.value)} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,fontFamily:FB}}>
              {REGIONS.map(r=><option key={r.name} value={r.name}>{r.name}</option>)}
            </select>
          </div>
          <div>
            <Label text="INCIDENT TYPE"/>
            <select value={form.incidentType} onChange={e=>update("incidentType",e.target.value)} style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,fontFamily:FB}}>
              <option value="water_contamination">Water Contamination</option>
              <option value="air_pollution">Air Pollution</option>
              <option value="land_destruction">Land Destruction</option>
              <option value="health_impact">Health Impact</option>
            </select>
          </div>
        </div>
        <div style={{marginBottom:10}}>
          <Label text="COMMUNITY NAME"/>
          <input value={form.communityName} onChange={e=>update("communityName",e.target.value)} placeholder="e.g. Newtown community near Tarkwa" style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>
        </div>
        <div style={{marginBottom:10}}>
          <Label text="REPORTER NAME (optional)"/>
          <input value={form.reporterName} onChange={e=>update("reporterName",e.target.value)} placeholder="Your name" style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>
        </div>
        <div style={{marginBottom:14}}>
          <Label text="DESCRIBE WHAT HAPPENED"/>
          <textarea value={form.incidentDescription} onChange={e=>update("incidentDescription",e.target.value)} rows={3} placeholder="Describe the contamination..." style={{width:"100%",background:P2,border:`1px solid ${BORDER}`,borderRadius:7,padding:"8px 11px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB,resize:"vertical"}}/>
        </div>
        <button onClick={()=>runLawyer(form)} disabled={lawyerLoading} style={{width:"100%",padding:"12px",borderRadius:8,border:"none",background:`linear-gradient(135deg,${RED},#BB2222)`,color:"white",fontSize:14,fontFamily:FB,fontWeight:600,cursor:"pointer",opacity:lawyerLoading?.7:1}}>
          {lawyerLoading?"Generating Evidence...":"Generate Court-Ready Evidence Package"}
        </button>
      </Card>
      {lawyerLoading&&<Spinner label="Compiling satellite evidence and human rights classifications..."/>}
      {!lawyerLoading&&lawyerData&&!lawyerData._error&&(
        <div>
          <Card color={RED+"44"}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:12}}>
              <div>
                <Label text="EVIDENCE PACKAGE"/>
                <div style={{fontFamily:FH,fontSize:17,color:TEXT,fontWeight:"normal",marginBottom:4}}>{lawyerData.classification}</div>
                <div style={{fontFamily:FM,fontSize:10,color:CYAN}}>Report ID: {lawyerData.report_id}</div>
              </div>
              <Tag label="COURT ADMISSIBLE" color={GREEN}/>
            </div>
            <InfoBox label="EXECUTIVE SUMMARY" value={lawyerData.executive_summary}/>
          </Card>
          <Card>
            <Label text="CONTAMINATION EVIDENCE"/>
            <MetricGrid items={[["MERCURY",`${lawyerData.contamination_evidence?.mercury_times_over_who_limit}x WHO`,RED],["ARSENIC",`${lawyerData.contamination_evidence?.arsenic_times_over_who_limit}x WHO`,AMBER],["TURBIDITY",`${lawyerData.contamination_evidence?.turbidity_times_over_safe}x safe`,AMBER]]}/>
            <InfoBox label="PRIMARY SOURCE" value={lawyerData.contamination_evidence?.primary_source}/>
          </Card>
          <Card>
            <Label text="HEALTH IMPACT"/>
            <MetricGrid items={[["DISEASE OUTBREAK",lawyerData.health_impact?.disease_outbreak_probability_30days,RED],["CHILDREN AT RISK",lawyerData.health_impact?.children_at_neurological_risk?.toLocaleString(),RED],["CASES/MONTH",lawyerData.health_impact?.expected_cases_monthly?.toLocaleString(),AMBER]]}/>
          </Card>
          <Card>
            <Label text="ECONOMIC DAMAGES"/>
            <MetricGrid items={[["PROPERTY",`GHS ${lawyerData.economic_damages?.property_and_livelihood_damage_ghs?.toLocaleString()}`,RED],["AGRICULTURE",`GHS ${lawyerData.economic_damages?.agricultural_productivity_loss_ghs?.toLocaleString()}`,AMBER],["TOTAL",`GHS ${lawyerData.economic_damages?.total_quantified_damages_ghs?.toLocaleString()}`,RED]]}/>
          </Card>
          <Card color={PURPLE+"33"}>
            <Label text="UN HUMAN RIGHTS VIOLATIONS" color={PURPLE}/>
            <BulletList items={lawyerData.un_human_rights_violations} color={RED} icon="ÃƒÂ¢Ã…Â¡Ã¢â‚¬â€œ"/>
          </Card>
          <Card>
            <Label text="SATELLITE EVIDENCE TIMELINE"/>
            {(lawyerData.satellite_evidence_timeline||[]).map((e,i)=>(
              <div key={i} style={{display:"flex",gap:12,padding:"9px 12px",background:P2,borderRadius:7,marginBottom:6}}>
                <div style={{fontFamily:FM,fontSize:9,color:CYAN,flexShrink:0,marginTop:2}}>{e.date}</div>
                <div style={{flex:1}}>
                  <div style={{fontFamily:FB,fontSize:12,color:TEXT,marginBottom:2}}>{e.event}</div>
                  <div style={{fontFamily:FM,fontSize:9,color:MUTED}}>{e.source} Ãƒâ€šÃ‚Â· {e.confidence}</div>
                </div>
              </div>
            ))}
          </Card>
          <Card>
            <Label text="RESPONSIBLE PARTIES"/>
            {(lawyerData.responsible_parties||[]).map((p,i)=>(
              <div key={i} style={{background:P2,borderRadius:8,padding:"12px 14px",marginBottom:10}}>
                <div style={{fontFamily:FB,fontSize:13,fontWeight:600,color:RED,marginBottom:4}}>{p.party}</div>
                <div style={{fontFamily:FB,fontSize:12,color:TEXT,marginBottom:4}}>{p.evidence}</div>
                <div style={{fontFamily:FM,fontSize:10,color:AMBER}}>Legal: {p.legal_basis}</div>
              </div>
            ))}
          </Card>
          <Card color={GREEN+"33"}>
            <Label text="LEGAL REMEDIES REQUESTED" color={GREEN}/>
            <BulletList items={lawyerData.legal_remedies_requested} color={GREEN} icon="ÃƒÂ¢Ã…â€œÃ¢â‚¬Å“"/>
          </Card>
        </div>
      )}
    </div>
  );
}

function DamTab({damData,damLoading,runDam}){

  const [form,setForm]=useState({
    pitName:"Tarkwa Mining Pit",
    lat:5.31,
    lng:-1.99,
    radius:1.5,
    insar_mm_30d:""
  });

  const update=(key,value)=>
    setForm(prev=>({
      ...prev,
      [key]:value
    }));

  const riskColor=(level)=>
    level==="CRITICAL"
      ? RED
      : level==="HIGH"
        ? AMBER
        : level==="MODERATE"
          ? "#F6C945"
          : GREEN;

  return(

    <div style={{
      width:"100%",
      height:"100%",
      overflowY:"auto",
      padding:20,
      background:BG
    }}>

      <div style={{
        fontFamily:FH,
        fontSize:22,
        color:TEXT,
        marginBottom:5
      }}>
        Pit Instability Early Warning
      </div>

      <div style={{
        fontFamily:FB,
        fontSize:12,
        color:MUTED,
        lineHeight:1.7,
        marginBottom:16
      }}>
        TerraGuard AI screens mining pits using Sentinel-2
        surface change, terrain slope, rainfall and optional
        processed Sentinel-1 InSAR displacement.
      </div>

      <Card>

        <div style={{
          display:"grid",
          gridTemplateColumns:
            "repeat(auto-fit,minmax(180px,1fr))",
          gap:10
        }}>

          <div>
            <Label text="PIT / LOCATION"/>
            <input
              type="text"
              value={form.pitName}
              onChange={e=>
                update(
                  "pitName",
                  e.target.value
                )
              }
              style={{
                width:"100%",
                background:P2,
                border:`1px solid ${BORDER}`,
                borderRadius:7,
                padding:"9px 10px",
                color:TEXT
              }}
            />
          </div>

          <div>
            <Label text="LATITUDE"/>
            <input
              type="number"
              step="0.0001"
              value={form.lat}
              onChange={e=>
                update(
                  "lat",
                  Number(
                    e.target.value
                  )
                )
              }
              style={{
                width:"100%",
                background:P2,
                border:`1px solid ${BORDER}`,
                borderRadius:7,
                padding:"9px 10px",
                color:TEXT
              }}
            />
          </div>

          <div>
            <Label text="LONGITUDE"/>
            <input
              type="number"
              step="0.0001"
              value={form.lng}
              onChange={e=>
                update(
                  "lng",
                  Number(
                    e.target.value
                  )
                )
              }
              style={{
                width:"100%",
                background:P2,
                border:`1px solid ${BORDER}`,
                borderRadius:7,
                padding:"9px 10px",
                color:TEXT
              }}
            />
          </div>

          <div>
            <Label text="RADIUS KM"/>
            <input
              type="number"
              step="0.1"
              value={form.radius}
              onChange={e=>
                update(
                  "radius",
                  Number(
                    e.target.value
                  )
                )
              }
              style={{
                width:"100%",
                background:P2,
                border:`1px solid ${BORDER}`,
                borderRadius:7,
                padding:"9px 10px",
                color:TEXT
              }}
            />
          </div>

          <div>
            <Label text="INSAR 30-DAY DISPLACEMENT MM - OPTIONAL"/>
            <input
              type="number"
              step="0.1"
              value={form.insar_mm_30d}
              placeholder="Leave blank if unavailable"
              onChange={e=>
                update(
                  "insar_mm_30d",
                  e.target.value
                )
              }
              style={{
                width:"100%",
                background:P2,
                border:`1px solid ${BORDER}`,
                borderRadius:7,
                padding:"9px 10px",
                color:TEXT
              }}
            />
          </div>

        </div>

        <button
          onClick={()=>
            runDam(form)
          }
          disabled={damLoading}
          style={{
            width:"100%",
            marginTop:14,
            padding:"12px",
            border:"none",
            borderRadius:8,
            background:
              `linear-gradient(135deg,${RED},#9F1D1D)`,
            color:"#fff",
            fontWeight:700,
            cursor:"pointer",
            opacity:
              damLoading
                ? .65
                : 1
          }}
        >
          {
            damLoading
              ? "Analysing satellite, terrain and rainfall..."
              : "Run Pit Instability Forecast"
          }
        </button>

      </Card>

      {
        damLoading &&
        <Spinner
          label="Running TerraGuard pit-instability screening..."
        />
      }

      {
        !damLoading &&
        damData?._error &&
        (
          <Card color={RED+"44"}>
            <div style={{
              color:RED
            }}>
              {damData._error}
            </div>
          </Card>
        )
      }

      {
        !damLoading &&
        damData &&
        !damData._error &&
        damData.forecast_windows &&
        (

          <>

            <div style={{
              display:"grid",
              gridTemplateColumns:
                "repeat(3,minmax(0,1fr))",
              gap:10,
              marginBottom:12
            }}>

              {
                [
                  [
                    "7 DAYS",
                    damData.forecast_windows.days_7
                  ],
                  [
                    "30 DAYS",
                    damData.forecast_windows.days_30
                  ],
                  [
                    "90 DAYS",
                    damData.forecast_windows.days_90
                  ]
                ].map(
                  ([label,data]) => (

                    <Card
                      key={label}
                      color={
                        riskColor(
                          data.level
                        )+"44"
                      }
                    >

                      <Label text={label}/>

                      <div style={{
                        fontFamily:FH,
                        fontSize:34,
                        color:
                          riskColor(
                            data.level
                          )
                      }}>
                        {
                          data.instability_risk_score_pct
                        }%
                      </div>

                      <div style={{
                        color:
                          riskColor(
                            data.level
                          ),
                        fontWeight:700,
                        marginTop:4
                      }}>
                        {data.level}
                      </div>

                    </Card>

                  )
                )
              }

            </div>

            <Card>

              <Label text="SATELLITE + TERRAIN OBSERVATIONS"/>

              <div style={{
                display:"grid",
                gridTemplateColumns:
                  "repeat(auto-fit,minmax(150px,1fr))",
                gap:8
              }}>

                {
                  Object.entries(
                    damData.satellite_observations || {}
                  ).map(
                    ([key,value]) => (

                      <div
                        key={key}
                        style={{
                          background:P2,
                          borderRadius:7,
                          padding:"9px 10px"
                        }}
                      >

                        <div style={{
                          color:MUTED,
                          fontSize:9,
                          textTransform:"uppercase"
                        }}>
                          {
                            key.replaceAll(
                              "_",
                              " "
                            )
                          }
                        </div>

                        <div style={{
                          color:TEXT,
                          marginTop:3,
                          fontSize:14
                        }}>
                          {
                            value === null
                              ? "Not available"
                              : String(value)
                          }
                        </div>

                      </div>

                    )
                  )
                }

              </div>

            </Card>

            <Card>

              <Label text="DOMINANT INSTABILITY DRIVERS"/>

              {
                (
                  damData.dominant_factors ||
                  []
                ).map(
                  (item,index) => (

                    <div
                      key={index}
                      style={{
                        display:"flex",
                        justifyContent:"space-between",
                        padding:"8px 0",
                        borderBottom:
                          `1px solid ${BORDER}`
                      }}
                    >

                      <span style={{
                        color:TEXT
                      }}>
                        {item.factor}
                      </span>

                      <span style={{
                        color:AMBER,
                        fontWeight:700
                      }}>
                        {item.severity_pct}%
                      </span>

                    </div>

                  )
                )
              }

            </Card>

            <Card color={AMBER+"33"}>

              <Label text="TERRAGUARD RECOMMENDATION"/>

              <div style={{
                lineHeight:1.7,
                color:TEXT,
                fontSize:13
              }}>
                {damData.recommendation}
              </div>

            </Card>

            <div style={{
              color:MUTED,
              fontSize:10,
              lineHeight:1.6,
              padding:"8px 3px 30px"
            }}>
              {damData.safety_note}
            </div>

          </>

        )
      }

    </div>

  );

}


function DecisionSupportTab({
  activeRegion,setActiveRegion,
  diseaseData,diseaseLoading,runDisease,
  riskData,riskLoading,runRisk,
  scData,scLoading,scScenario,setScScenario,scIntensity,setScIntensity,scRegion,setScRegion,runScenario,
  airData,airLoading,runAir,
  insuranceData,insuranceLoading,runInsurance,
  damData,damLoading,runDam,
}){
  const [activeSection,setActiveSection]=useState("disease");
  const ss={fontFamily:FB};
  const sm={fontFamily:FB};

  const SECTIONS=[
    {key:"disease",label:"Disease Risk",desc:"6 predictive health models"},
    {key:"risk",label:"Risk Matrix",desc:"Quantum kernel risk scoring"},
    {key:"scenario",label:"Scenario Simulator",desc:"What-if policy analysis"},
    {key:"air",label:"Air Quality",desc:"Mercury vapour & PM2.5"},
    {key:"crop",label:"Crop Insurance",desc:"Parametric satellite insurance"},
    {key:"dam",label:"Pit Collapse",desc:"7 / 30 / 90 day instability early warning"},
  ];

  return(
    <div className="tab-content" style={{background:BG}}>
      <div style={{padding:"16px 20px",borderBottom:`1px solid ${BORDER}`,display:"flex",gap:8,alignItems:"center",flexWrap:"wrap"}}>
        <div style={{...ss,fontSize:16,fontWeight:600,color:TEXT,marginRight:8}}>Decision Support</div>
        {SECTIONS.map(s=>(
          <button key={s.key} onClick={()=>setActiveSection(s.key)}
            style={{padding:"5px 12px",borderRadius:6,fontSize:12,fontWeight:activeSection===s.key?600:400,border:`1px solid ${activeSection===s.key?CYAN:BORDER2}`,background:activeSection===s.key?`${CYAN}14`:"transparent",color:activeSection===s.key?CYAN:MUTED,cursor:"pointer",whiteSpace:"nowrap"}}>
            {s.label}
          </button>
        ))}
      </div>

      {/* Region selector */}
      <div style={{padding:"10px 20px",borderBottom:`1px solid ${BORDER}`,display:"flex",gap:6,flexWrap:"wrap",alignItems:"center"}}>
        <span style={{...sm,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginRight:4}}>Region</span>
        {REGIONS.map(r=>(
          <button key={r.name} onClick={()=>{setActiveRegion(r.name);setScRegion&&setScRegion(r.name);}}
            style={{padding:"4px 9px",borderRadius:5,fontSize:11,fontWeight:activeRegion===r.name?600:400,border:`1px solid ${activeRegion===r.name?CYAN:BORDER2}`,background:activeRegion===r.name?`${CYAN}10`:"transparent",color:activeRegion===r.name?CYAN:MUTED,cursor:"pointer"}}>
            {r.name.replace(" Region","")}
          </button>
        ))}
        {activeRegion&&(
          <button onClick={()=>{
            if(activeSection==="disease") runDisease(activeRegion);
            else if(activeSection==="risk") runRisk(activeRegion);
            else if(activeSection==="air") runAir(activeRegion);
            else if(activeSection==="crop") runInsurance(activeRegion);
            else if(activeSection==="dam") runDam(activeRegion);
            else if(activeSection==="scenario") runScenario(scRegion||activeRegion,scScenario,scIntensity);
          }} className="btn-primary btn" style={{marginLeft:8}}>
            Run {SECTIONS.find(s=>s.key===activeSection)?.label}
          </button>
        )}
      </div>

      {/* Content */}
      <div style={{flex:1,overflowY:"auto",padding:20}}>
        {activeSection==="disease"&&<DiseaseTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} diseaseData={diseaseData} diseaseLoading={diseaseLoading} runDisease={runDisease} embedded={true}/>}
        {activeSection==="risk"&&<RiskTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} riskData={riskData} riskLoading={riskLoading} runRisk={runRisk} embedded={true}/>}
        {activeSection==="scenario"&&<ScenarioTab scRegion={scRegion} setScRegion={setScRegion} scScenario={scScenario} setScScenario={setScScenario} scIntensity={scIntensity} setScIntensity={setScIntensity} scData={scData} scLoading={scLoading} runScenario={runScenario} embedded={true}/>}
        {activeSection==="air"&&<AirTab airData={airData} airLoading={airLoading} runAir={runAir} embedded={true}/>}
        {activeSection==="crop"&&<InsuranceTab insuranceData={insuranceData} insuranceLoading={insuranceLoading} runInsurance={runInsurance} embedded={true}/>}
        {activeSection==="dam"&&<DamTab damData={damData} damLoading={damLoading} runDam={runDam} embedded={true}/>}
      </div>
    </div>
  );
}

// ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ QUANTUM HUB TAB ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬
// Combines: Quantum Optimizer + Criminal Network
function QuantumHubTab({
  activeRegion,setActiveRegion,
  qData,qLoading,qType,setQType,runQuantum,
  criminalData,criminalLoading,runCriminal,
}){
  const [simData,setSimData]=useState(null); const [simLoading,setSimLoading]=useState(false);
  const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";
  const runSimulation=async(reg)=>{setSimLoading(true);try{const r=await fetch(BACKEND+"/quantum/risk-scorer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({region:reg||activeRegion})});setSimData(await r.json());}catch(e){setSimData({_error:e.message});}finally{setSimLoading(false);}};
  const [activeSection,setActiveSection]=useState("simulation");
  const ss={fontFamily:FB};
  const sm={fontFamily:FB};

  const SECTIONS=[
    {key:"simulation",label:"Quantum Simulation",desc:"4-qubit state-vector risk circuit"},
    {key:"optimizer",label:"Optimization",desc:"Quantum-inspired land and route heuristics"},
    {key:"criminal",label:"Criminal Network",desc:"Supply chain and network analysis"},
  ];

  return(
    <div className="tab-content" style={{background:BG}}>
      <div style={{padding:"16px 20px",borderBottom:`1px solid ${BORDER}`,display:"flex",gap:8,alignItems:"center",flexWrap:"wrap"}}>
        <div style={{...ss,fontSize:16,fontWeight:600,color:TEXT,marginRight:8}}>Quantum Analysis</div>
        {SECTIONS.map(s=>(
          <button key={s.key} onClick={()=>setActiveSection(s.key)}
            style={{padding:"5px 12px",borderRadius:6,fontSize:12,fontWeight:activeSection===s.key?600:400,border:`1px solid ${activeSection===s.key?PURPLE:BORDER2}`,background:activeSection===s.key?`${PURPLE}14`:"transparent",color:activeSection===s.key?PURPLE:MUTED,cursor:"pointer"}}>
            {s.label}
          </button>
        ))}
      </div>

      {/* Region selector */}
      <div style={{padding:"10px 20px",borderBottom:`1px solid ${BORDER}`,display:"flex",gap:6,flexWrap:"wrap",alignItems:"center"}}>
        <span style={{...sm,fontSize:9,color:MUTED,letterSpacing:".08em",textTransform:"uppercase",marginRight:4}}>Region</span>
        {REGIONS.map(r=>(
          <button key={r.name} onClick={()=>{setActiveRegion(r.name);if(activeSection==="simulation") runSimulation(r.name); else if(activeSection==="optimizer") runQuantum(r.name,qType); else runCriminal(r.name);}}
            style={{padding:"4px 9px",borderRadius:5,fontSize:11,fontWeight:activeRegion===r.name?600:400,border:`1px solid ${activeRegion===r.name?PURPLE:BORDER2}`,background:activeRegion===r.name?`${PURPLE}10`:"transparent",color:activeRegion===r.name?PURPLE:MUTED,cursor:"pointer"}}>
            {r.name.replace(" Region","")}
          </button>
        ))}
      </div>

      <div style={{flex:1,overflowY:"auto",padding:20}}>
        {activeSection==="simulation"&&<div>
          <div className="card" style={{marginBottom:14}}>
            <div style={{...ss,fontSize:18,fontWeight:700,color:TEXT}}>4-Qubit Variational Risk Simulation</div>
            <div style={{...sm,fontSize:11,color:MUTED,marginTop:5,lineHeight:1.6}}>Local state-vector simulation with RY angle encoding, CNOT entanglement and a variational layer. This is a simulated quantum circuit, not physical quantum hardware.</div>
            <button className="btn-primary btn" onClick={()=>runSimulation(activeRegion)} style={{marginTop:12}}>{simLoading?"Simulating...":"Run Quantum Simulation"}</button>
          </div>
          {simData&&!simData._error&&<div className="card">
            <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8,marginBottom:12}}>
              {[["Qubits",simData.simulation?.qubits],["Gates",simData.simulation?.gates],["Classical score",`${simData.classicalScore}%`],["Quantum risk",`${simData.overallScore}%`]].map(([l,v])=><div key={l} style={{background:BG,padding:12,borderRadius:8}}><div style={{...sm,fontSize:9,color:MUTED}}>{l}</div><div style={{...ss,fontSize:18,fontWeight:700,color:l==="Quantum risk"?PURPLE:TEXT,marginTop:4}}>{v}</div></div>)}
            </div>
            <div style={{...sm,fontSize:11,color:TEXT2,lineHeight:1.7}}>{simData.explanation}</div>
            <div style={{...sm,fontSize:10,color:MUTED,marginTop:10}}>Circuit: {simData.simulation?.encoding}</div>
            <div style={{display:"flex",gap:7,flexWrap:"wrap",marginTop:10}}>{(simData.simulation?.top_basis_states||[]).map(x=><Tag key={x.state} label={`${x.state} ${x.probability_pct}%`} color={PURPLE}/>)}</div>
          </div>}
        </div>}
        {activeSection==="optimizer"&&<QuantumTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} qData={qData} qLoading={qLoading} qType={qType} setQType={setQType} runQuantum={runQuantum} embedded={true}/>}
        {activeSection==="criminal"&&<CriminalTab criminalData={criminalData} criminalLoading={criminalLoading} runCriminal={runCriminal} embedded={true}/>}
      </div>
    </div>
  );
}

// ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ ANNOTATION TAB ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬
// ML training data collection tool
// Labels satellite tiles for CNN/Random Forest training
function AnnotateTab(){
  const ss={fontFamily:FB};
  const sm={fontFamily:FB};
  // Use local backend when running on localhost, Render when deployed
  const API=typeof window!=="undefined"&&window.location.hostname==="localhost"
    ?"http://localhost:5000"
    :"https://qgif-backen.onrender.com";

  const LABELS=[
    {key:"mining",label:"Mining",color:"#EF4444",desc:"Illegal mining pit, excavation, or tailings"},
    {key:"forest",label:"Forest",color:"#10B981",desc:"Dense healthy vegetation or forest cover"},
    {key:"water",label:"Water",color:"#0EA5E9",desc:"River, lake, or water body"},
    {key:"farmland",label:"Farmland",color:"#F59E0B",desc:"Agricultural land, crops, or farm clearing"},
    {key:"settlement",label:"Settlement",color:"#8B5CF6",desc:"Town, village, buildings, or urban area"},
    {key:"uncertain",label:"Uncertain",color:"#94A3B8",desc:"Unclear ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â needs second reviewer"},
  ];

  const KNOWN_MINING=[
    // Original 8 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â core Western Region gold belt
    {name:"Tarkwa (Western Region)",lat:5.31,lng:-1.99,type:"mining"},
    {name:"Obuasi (Ashanti Region)",lat:6.20,lng:-1.68,type:"mining"},
    {name:"Prestea (Western Region)",lat:5.43,lng:-2.14,type:"mining"},
    {name:"Bogoso (Western Region)",lat:5.54,lng:-2.07,type:"mining"},
    {name:"Dunkwa (Central Region)",lat:5.97,lng:-1.78,type:"mining"},
    {name:"Konongo (Ashanti Region)",lat:6.62,lng:-1.22,type:"mining"},
    {name:"Bibiani (Western Region)",lat:6.46,lng:-2.32,type:"mining"},
    {name:"Amenfi (Western Region)",lat:5.75,lng:-2.35,type:"mining"},
    // 6 additional known mining areas
    {name:"Kenyase (Brong-Ahafo)",lat:7.05,lng:-2.39,type:"mining"},
    {name:"Akwatia (Eastern Region)",lat:6.05,lng:-0.81,type:"mining"},
    {name:"Manso Nkwanta (Ashanti)",lat:6.34,lng:-2.05,type:"mining"},
    {name:"Sefwi Bekwai (Western North)",lat:6.21,lng:-2.58,type:"mining"},
    {name:"Adansi (Ashanti)",lat:6.13,lng:-1.49,type:"mining"},
    {name:"Pra River near Twifo Praso",lat:5.62,lng:-1.55,type:"mining"},
    // Additional verified Ghana gold belt mining sites
    {name:"Wassa Akropong (Western)",lat:5.49,lng:-2.08,type:"mining"},
    {name:"Hemang (Central Region)",lat:5.70,lng:-1.85,type:"mining"},
    {name:"Nsuta (Western Region)",lat:5.14,lng:-1.88,type:"mining"},
    {name:"Ayanfuri (Central Region)",lat:5.93,lng:-1.97,type:"mining"},
    {name:"Fomena (Ashanti Region)",lat:6.27,lng:-1.55,type:"mining"},
    {name:"Jacobu (Ashanti Region)",lat:6.38,lng:-1.72,type:"mining"},
    {name:"Abirem (Eastern Region)",lat:6.17,lng:-1.07,type:"mining"},
    {name:"Oda (Eastern Region)",lat:5.92,lng:-0.98,type:"mining"},
    {name:"Afoako (Eastern Region)",lat:6.08,lng:-0.92,type:"mining"},
    {name:"Anyinam (Eastern Region)",lat:6.20,lng:-0.88,type:"mining"},
    {name:"Ntronang (Eastern Region)",lat:6.35,lng:-0.75,type:"mining"},
    {name:"Asuom (Eastern Region)",lat:6.42,lng:-0.68,type:"mining"},
    {name:"Ankobra River Zone (Western)",lat:5.18,lng:-2.32,type:"mining"},
    {name:"Bonsa River Zone (Western)",lat:5.02,lng:-1.97,type:"mining"},
    {name:"Aboso (Western Region)",lat:5.36,lng:-1.94,type:"mining"},
    {name:"Damang (Western Region)",lat:5.54,lng:-1.98,type:"mining"},
    {name:"Iduapriem (Western Region)",lat:5.22,lng:-1.96,type:"mining"},
    {name:"Nzema (Western Region)",lat:4.92,lng:-2.15,type:"mining"},
    {name:"Wassa Amenfi West",lat:5.67,lng:-2.47,type:"mining"},
    {name:"Wassa Amenfi East",lat:5.81,lng:-2.19,type:"mining"},
    {name:"Asankrangwa (Western)",lat:5.78,lng:-2.52,type:"mining"},
    {name:"Enchi (Western Region)",lat:5.83,lng:-2.82,type:"mining"},
    {name:"Sefwi Wiawso (Western)",lat:6.21,lng:-2.49,type:"mining"},
    {name:"Juaboso (Western Region)",lat:6.73,lng:-2.74,type:"mining"},
    {name:"Bia River mining zone",lat:6.38,lng:-3.05,type:"mining"},
    {name:"Tano River mining zone (Brong-Ahafo)",lat:7.28,lng:-2.51,type:"mining"},
    {name:"Offin River Zone (Ashanti)",lat:6.45,lng:-1.88,type:"mining"},
    {name:"Birim River Zone (Eastern)",lat:6.12,lng:-1.20,type:"mining"},
    {name:"Anum (Eastern Region)",lat:6.58,lng:-0.70,type:"mining"},
    {name:"Kwabeng (Eastern Region)",lat:6.33,lng:-0.58,type:"mining"},
    {name:"Asiakwa (Eastern Region)",lat:6.50,lng:-0.63,type:"mining"},
    {name:"Akim Oda (Eastern Region)",lat:5.93,lng:-0.99,type:"mining"},
    {name:"Akim Swedru (Eastern Region)",lat:6.00,lng:-0.73,type:"mining"},
    {name:"Akim Tafo (Eastern Region)",lat:6.22,lng:-0.73,type:"mining"},
    {name:"Mamponteng (Ashanti)",lat:6.80,lng:-1.38,type:"mining"},
    {name:"Offinso (Ashanti Region)",lat:7.07,lng:-1.65,type:"mining"},
    {name:"Tepa (Ashanti Region)",lat:6.98,lng:-2.01,type:"mining"},
    {name:"Kukuom (Brong-Ahafo)",lat:7.12,lng:-2.56,type:"mining"},
    {name:"Goaso (Brong-Ahafo)",lat:6.80,lng:-2.52,type:"mining"},
    {name:"Hwidiem (Brong-Ahafo)",lat:6.90,lng:-2.36,type:"mining"},
    {name:"Dormaa Ahenkro (Brong-Ahafo)",lat:7.30,lng:-2.85,type:"mining"},
    {name:"Nkoranza (Brong-Ahafo)",lat:7.55,lng:-1.70,type:"mining"},
    {name:"Pru River mining zone",lat:8.01,lng:-1.18,type:"mining"},
  ];

  const KNOWN_CLEAN=[
    // Original 8
    {name:"Lawra (Upper West Region)",lat:10.63,lng:-2.91,type:"forest"},
    {name:"Wa (Upper West Region)",lat:10.06,lng:-2.50,type:"forest"},
    {name:"Damongo (Northern Region)",lat:9.08,lng:-1.82,type:"farmland"},
    {name:"Bolgatanga (Upper East Region)",lat:10.78,lng:-0.85,type:"farmland"},
    {name:"Keta (Volta Region)",lat:5.91,lng:0.99,type:"water"},
    {name:"Winneba (Central Region)",lat:5.35,lng:-0.63,type:"settlement"},
    {name:"Cape Coast (Central Region)",lat:5.10,lng:-1.24,type:"settlement"},
    {name:"Hohoe (Volta Region)",lat:7.15,lng:0.47,type:"forest"},
    // 6 new settlements
    {name:"Accra (Greater Accra) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â capital",lat:5.56,lng:-0.21,type:"settlement"},
    {name:"Kumasi (Ashanti) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â second city",lat:6.69,lng:-1.62,type:"settlement"},
    {name:"Tamale (Northern Region) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â northern capital",lat:9.40,lng:-0.84,type:"settlement"},
    {name:"Sekondi-Takoradi (Western) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â port city",lat:4.93,lng:-1.74,type:"settlement"},
    {name:"Sunyani (Bono) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â university town",lat:7.34,lng:-2.33,type:"settlement"},
    {name:"Ho (Volta) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â regional capital",lat:6.61,lng:0.47,type:"settlement"},
    // 8 new protected areas
    {name:"Kakum National Park (Central) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â protected forest",lat:5.35,lng:-1.38,type:"forest"},
    {name:"Mole National Park (Savannah) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â protected savanna",lat:9.27,lng:-1.85,type:"forest"},
    {name:"Bui National Park (Bono) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â protected forest",lat:8.30,lng:-2.31,type:"forest"},
    {name:"Lake Volta near Yeji (Bono East) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â clean water",lat:8.21,lng:-0.66,type:"water"},
    {name:"Atwima Mponua Forest Reserve (Ashanti)",lat:6.50,lng:-2.05,type:"forest"},
    {name:"Bia Conservation Area (Western North) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â primary forest",lat:6.55,lng:-3.08,type:"forest"},
    {name:"Owabi Wildlife Sanctuary (Ashanti) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â wetland",lat:6.76,lng:-1.69,type:"water"},
    {name:"Lake Bosumtwi (Ashanti) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â crater lake",lat:6.50,lng:-1.41,type:"water"},
  ];

  const ALL_LOCATIONS=[...KNOWN_MINING,...KNOWN_CLEAN];

  // Ghana geographic bounds for random sampling
  const GHANA_BOUNDS={lat_min:4.7,lat_max:11.1,lng_min:-3.2,lng_max:1.1};
  const generateRandomLocation=()=>{
    const lat=GHANA_BOUNDS.lat_min+Math.random()*(GHANA_BOUNDS.lat_max-GHANA_BOUNDS.lat_min);
    const lng=GHANA_BOUNDS.lng_min+Math.random()*(GHANA_BOUNDS.lng_max-GHANA_BOUNDS.lng_min);
    return {
      name:`Random Location (${lat.toFixed(3)}Ãƒâ€šÃ‚Â°N, ${lng.toFixed(3)}Ãƒâ€šÃ‚Â°E)`,
      lat:Math.round(lat*1000)/1000,
      lng:Math.round(lng*1000)/1000,
      type:"random"
    };
  };

  const [mode,setMode]=useState("known"); // "known" or "random"
  const [randomLoc,setRandomLoc]=useState(null);

  const [annotations,setAnnotations]=useState(()=>{
    try{const s=localStorage.getItem("qgif_annotations");return s?JSON.parse(s):[];}
    catch(e){return [];}
  });
  const [currentIdx,setCurrentIdx]=useState(0);
  const [loading,setLoading]=useState(false);
  const [currentData,setCurrentData]=useState(null);
  const [error,setError]=useState(null);
  const [annotatorName,setAnnotatorName]=useState("Maxwell");
  const [showExport,setShowExport]=useState(false);

  const saveAnnotations=(ann)=>{
    setAnnotations(ann);
    try{localStorage.setItem("qgif_annotations",JSON.stringify(ann));}catch(e){}
  };

  const loadLocationByCoords=async(loc)=>{
    if(!loc)return;
    setLoading(true);setCurrentData(null);setError(null);
    try{
      const r=await fetch(API+"/detect-live",{
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({lat:loc.lat,lng:loc.lng,name:loc.name})
      });
      const d=await r.json();
      const flat={
        ...d,
        location:loc,
        ndvi_mean:d.satellite_indices?.ndvi_mean||0,
        ndvi_p10:d.satellite_indices?.ndvi_p10||0,
        bsi_mean:d.satellite_indices?.bsi_mean||0,
        bsi_change_mean:d.satellite_indices?.bsi_change_from_baseline||0,
        mndwi_mean:d.satellite_indices?.mndwi_mean||0,
        ior_mean:d.satellite_indices?.iron_oxide_ratio||0,
        cmr_mean:d.satellite_indices?.clay_mineral_ratio||0,
        ndvi_change_mean:d.satellite_indices?.ndvi_change_from_baseline||0,
        water_fraction_pct:d.satellite_indices?.water_coverage_pct||0,
        current_date:d.imagery?.current_image_date||"",
        mining_score:d.mining_detection?.score||0,
      };
      setCurrentData(flat);
    }catch(e){
      setError("Could not load satellite data: "+e.message);
    }finally{setLoading(false);}
  };

  const loadLocation=async(idx)=>{
    const loc=ALL_LOCATIONS[idx];
    await loadLocationByCoords(loc);
  };

  const loadRandomLocation=async()=>{
    const loc=generateRandomLocation();
    setRandomLoc(loc);
    setMode("random");
    await loadLocationByCoords(loc);
  };

  useEffect(()=>{if(mode==="known")loadLocation(currentIdx);},[currentIdx,mode]);

  const handleLabel=(labelKey)=>{
    if(!currentData)return;
    const loc=mode==="random"?randomLoc:ALL_LOCATIONS[currentIdx];
    if(!loc)return;
    const ann={
      id:Date.now(),
      annotator:annotatorName,
      annotated_at:new Date().toISOString(),
      location_name:loc.name,
      lat:loc.lat,
      lng:loc.lng,
      label:labelKey,
      suggested_label:loc.type,
      source:mode==="random"?"random_sample":"known_location",
      satellite_date:currentData.current_date||"",
      ndvi_mean:currentData.ndvi_mean||0,
      ndvi_p10:currentData.ndvi_p10||0,
      bsi_mean:currentData.bsi_mean||0,
      bsi_change:currentData.bsi_change_mean||0,
      mndwi_mean:currentData.mndwi_mean||0,
      ior_mean:currentData.ior_mean||0,
      cmr_mean:currentData.cmr_mean||0,
      ndvi_change:currentData.ndvi_change_mean||0,
      degradation_gap:Math.round(((currentData.ndvi_mean||0)-(currentData.ndvi_p10||0))*1000)/1000,
      water_fraction:currentData.water_fraction_pct||0,
      mining_score:currentData.mining_score||0,
    };
    const updated=[...annotations,ann];
    saveAnnotations(updated);
    // Advance based on mode
    if(mode==="random"){
      loadRandomLocation(); // get next random
    }else{
      if(currentIdx<ALL_LOCATIONS.length-1){
        setCurrentIdx(currentIdx+1);
      }else{
        setCurrentIdx(0);
      }
    }
  };

  const skipLocation=()=>{
    if(mode==="random"){
      loadRandomLocation();
    }else{
      if(currentIdx<ALL_LOCATIONS.length-1) setCurrentIdx(currentIdx+1);
      else setCurrentIdx(0);
    }
  };

  const exportCSV=()=>{
    if(annotations.length===0)return;
    // Filter: include all annotations EXCEPT uncertain ones that have not been reviewed
    // Professor Nimbe requirement #4: "weak labels do not pollute the training data"
    const trainable=annotations.filter(a=>a.label!=="uncertain"||a.reviewed_by);
    if(trainable.length===0){alert("No annotations ready for training. Mark labels or send uncertain ones for second review.");return;}
    const headers=["id","annotator","annotated_at","location_name","lat","lng","label","original_label","reviewed_by","reviewed_at","suggested_label","source","satellite_date","ndvi_mean","ndvi_p10","bsi_mean","bsi_change","mndwi_mean","ior_mean","cmr_mean","ndvi_change","degradation_gap","water_fraction","mining_score"];
    const rows=trainable.map(a=>headers.map(h=>{
      const v=a[h];
      if(v===undefined||v===null)return'';
      // Quote strings containing commas
      const s=String(v);
      return s.includes(',')?`"${s}"`:s;
    }).join(','));
    const csv=[headers.join(','),...rows].join('\n');
    const blob=new Blob([csv],{type:'text/csv'});
    const url=URL.createObjectURL(blob);
    const a=document.createElement('a');
    a.href=url;a.download='qgif_training_dataset.csv';
    document.body.appendChild(a);a.click();
    document.body.removeChild(a);URL.revokeObjectURL(url);
    alert(`Exported ${trainable.length} training-ready annotations.\n${annotations.length-trainable.length} uncertain annotations excluded (need second review).`);
  };

  const clearAnnotations=()=>{
    if(window.confirm('Clear all annotations? This cannot be undone.')){
      saveAnnotations([]);
    }
  };

  const counts=LABELS.reduce((acc,l)=>{
    acc[l.key]=annotations.filter(a=>a.label===l.key).length;
    return acc;
  },{});
  const total=annotations.length;
  const target=500;
  const progress=Math.min(100,Math.round((total/target)*100));
  const loc=mode==="random"?randomLoc:ALL_LOCATIONS[currentIdx];
  const miningCount=counts.mining||0;
  const cleanCount=(counts.forest||0)+(counts.water||0)+(counts.farmland||0)+(counts.settlement||0);
  const uncertainCount=counts.uncertain||0;
  const balanceWarning=miningCount>0&&cleanCount>0?(Math.max(miningCount,cleanCount)/Math.min(miningCount,cleanCount)>3):false;

  return(
    <div className="tab-content" style={{background:BG}}>
      <div className="tab-inner" style={{margin:"0 auto"}}>

        {/* Header */}
        <div style={{marginBottom:20}}>
          <div style={{...ss,fontSize:18,fontWeight:600,color:TEXT,marginBottom:4,letterSpacing:"-.02em"}}>ML Training Data ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Annotation Tool</div>
          <div style={{...sm,fontSize:9,color:MUTED,letterSpacing:".1em",textTransform:"uppercase"}}>Label satellite locations to train the mining detection model</div>
        </div>

        {/* MODE SWITCHER */}
        <div className="card" style={{marginBottom:16,display:"flex",gap:6,padding:"8px"}}>
          <button onClick={()=>{setMode("known");setCurrentIdx(0);}} style={{flex:1,padding:"10px 14px",borderRadius:6,border:`1px solid ${mode==="known"?CYAN:BORDER}`,background:mode==="known"?`${CYAN}14`:"transparent",color:mode==="known"?CYAN:MUTED,fontSize:13,fontWeight:600,cursor:"pointer",fontFamily:"Inter,sans-serif"}}>
            Known Locations ({ALL_LOCATIONS.length} preloaded)
          </button>
          <button onClick={loadRandomLocation} style={{flex:1,padding:"10px 14px",borderRadius:6,border:`1px solid ${mode==="random"?PURPLE:BORDER}`,background:mode==="random"?`${PURPLE}14`:"transparent",color:mode==="random"?PURPLE:MUTED,fontSize:13,fontWeight:600,cursor:"pointer",fontFamily:"Inter,sans-serif"}}>
            Random Ghana Location
          </button>
        </div>

        {/* Progress */}
        <div className="card" style={{marginBottom:16}}>
          <div className="section-label">Dataset Progress</div>
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:8}}>
            <div style={{...sm,fontSize:13,color:CYAN,fontWeight:500}}>{total} labeled</div>
            <div style={{...sm,fontSize:12,color:MUTED}}>{Math.max(0,target - total)} remaining to reach target of {target}</div>
          </div>
          <div style={{height:8,background:"rgba(14,165,233,.1)",borderRadius:4,marginBottom:12,overflow:"hidden"}}>
            <div style={{height:"100%",width:`${progress}%`,background:`linear-gradient(90deg,${CYAN},${GREEN})`,borderRadius:4,transition:"width .5s ease"}}/>
          </div>
          {/* Balance indicator */}
          <div style={{display:"flex",gap:8,marginBottom:10,background:BG,padding:"8px 10px",borderRadius:6}}>
            <div style={{flex:1,textAlign:"center"}}>
              <div style={{...sm,fontSize:9,color:MUTED}}>MINING</div>
              <div style={{...sm,fontSize:16,fontWeight:600,color:RED}}>{miningCount}</div>
            </div>
            <div style={{width:1,background:BORDER}}/>
            <div style={{flex:1,textAlign:"center"}}>
              <div style={{...sm,fontSize:9,color:MUTED}}>NOT MINING</div>
              <div style={{...sm,fontSize:16,fontWeight:600,color:GREEN}}>{cleanCount}</div>
            </div>
            <div style={{width:1,background:BORDER}}/>
            <div style={{flex:1,textAlign:"center"}}>
              <div style={{...sm,fontSize:9,color:MUTED}}>UNCERTAIN</div>
              <div style={{...sm,fontSize:16,fontWeight:600,color:"#94A3B8"}}>{uncertainCount}</div>
            </div>
          </div>
          {balanceWarning&&<div style={{...sm,fontSize:10,color:AMBER,marginBottom:8}}>ÃƒÂ¢Ã…Â¡Ã‚Â  Dataset is unbalanced ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â try to add more of the smaller class</div>}
          <div style={{display:"grid",gridTemplateColumns:"repeat(6,1fr)",gap:6}}>
            {LABELS.map(l=>(
              <div key={l.key} style={{background:BG,borderRadius:6,padding:"8px 4px",textAlign:"center",border:`1px solid ${l.color}22`}}>
                <div style={{...sm,fontSize:16,fontWeight:600,color:l.color}}>{counts[l.key]||0}</div>
                <div style={{...sm,fontSize:8,color:MUTED,marginTop:2}}>{l.label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Annotator name */}
        <div className="card" style={{marginBottom:16,display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}>
          <div style={{...sm,fontSize:10,color:MUTED,whiteSpace:"nowrap"}}>ANNOTATOR</div>
          <input className="input" value={annotatorName} onChange={e=>setAnnotatorName(e.target.value)} style={{maxWidth:200}}/>
          <div style={{...sm,fontSize:10,color:MUTED,flex:1}}>{mode==="random"?"Random sampling mode":`Location ${currentIdx+1} of ${ALL_LOCATIONS.length}`}</div>
          <button className="btn-outline btn btn-sm" onClick={skipLocation}>Skip</button>
          {mode==="random"&&<button className="btn-outline btn btn-sm" onClick={loadRandomLocation}>New Random</button>}
        </div>

        {/* Current location */}
        <div className="card" style={{marginBottom:16,borderColor:`rgba(14,165,233,.25)`}}>
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:12,flexWrap:"wrap",gap:8}}>
            <div>
              <div style={{...sm,fontSize:9,color:MUTED,marginBottom:4}}>CURRENT LOCATION TO LABEL</div>
              <div style={{...ss,fontSize:15,fontWeight:600,color:TEXT}}>{loc?.name}</div>
              <div style={{...sm,fontSize:10,color:MUTED,marginTop:2}}>{loc?.lat}Ãƒâ€šÃ‚Â°N, {loc?.lng}Ãƒâ€šÃ‚Â°E</div>
            </div>
            <div style={{background:`${loc?.type==="mining"?RED:loc?.type==="random"?PURPLE:GREEN}14`,border:`1px solid ${loc?.type==="mining"?RED:loc?.type==="random"?PURPLE:GREEN}44`,borderRadius:6,padding:"4px 10px"}}>
              <div style={{...sm,fontSize:9,color:MUTED}}>{loc?.type==="random"?"SOURCE":"SUGGESTED"}</div>
              <div style={{...sm,fontSize:11,fontWeight:600,color:loc?.type==="mining"?RED:loc?.type==="random"?PURPLE:GREEN}}>{loc?.type==="random"?"RANDOM SAMPLE":loc?.type?.toUpperCase()}</div>
            </div>
          </div>

          {/* Satellite data */}
          {loading&&<div style={{...ss,fontSize:12,color:AMBER,display:"flex",alignItems:"center",gap:6,marginBottom:12}}><span style={{width:6,height:6,borderRadius:"50%",background:AMBER,display:"inline-block",animation:"blink 1s infinite"}}/>Querying Earth Engine for satellite data...</div>}
          {error&&<div style={{...ss,fontSize:12,color:RED,marginBottom:12}}>{error}</div>}

          {currentData&&!loading&&(
            <div>
              <div style={{...sm,fontSize:9,color:GREEN,marginBottom:8,display:"flex",alignItems:"center",gap:5}}>
                <span style={{width:5,height:5,borderRadius:"50%",background:GREEN,display:"inline-block"}}/>
                LIVE SENTINEL-2 Ãƒâ€šÃ‚Â· {currentData.current_date||""}
              </div>
              <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(80px,1fr))",gap:6,marginBottom:12}}>
                {[
                  ["NDVI",currentData.ndvi_mean,v=>v>0.5?GREEN:v>0.3?AMBER:RED],
                  ["BSI",currentData.bsi_mean,v=>v>0.2?RED:v>0?AMBER:GREEN],
                  ["BSI Chg",currentData.bsi_change_mean,v=>v>0.05?RED:v>0?AMBER:GREEN],
                  ["MNDWI",currentData.mndwi_mean,v=>v>0.1?CYAN:GREEN],
                  ["Iron Ox",currentData.ior_mean,v=>v>1.5?RED:v>1.2?AMBER:GREEN],
                  ["Deg Gap",Math.round(((currentData.ndvi_mean||0)-(currentData.ndvi_p10||0))*1000)/1000,v=>v>0.3?RED:v>0.15?AMBER:GREEN],
                ].map(([label,val,colorFn])=>(
                  <div key={label} className="stat-box">
                    <div className="stat-label">{label}</div>
                    <div style={{...sm,fontSize:14,fontWeight:600,color:colorFn(val||0)}}>{Math.round((val||0)*1000)/1000}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Label buttons */}
          <div style={{...sm,fontSize:9,color:MUTED,marginBottom:8,letterSpacing:".08em"}}>SELECT THE CORRECT LABEL FOR THIS LOCATION:</div>
          <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
            {LABELS.map(l=>(
              <button key={l.key} onClick={()=>handleLabel(l.key)}
                disabled={loading||!currentData}
                style={{flex:1,minWidth:100,padding:"12px 8px",borderRadius:7,border:`2px solid ${l.color}`,background:`${l.color}12`,color:l.color,fontSize:13,fontWeight:700,cursor:loading||!currentData?"not-allowed":"pointer",fontFamily:"Inter,'Segoe UI',sans-serif",transition:"all .15s",opacity:loading||!currentData?0.5:1}}>
                {l.label}
                <div style={{fontSize:10,fontWeight:400,opacity:.8,marginTop:2}}>{l.desc}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Location list */}
        <div className="card" style={{marginBottom:16}}>
          <div className="section-label">All Locations ({ALL_LOCATIONS.length} total)</div>
          <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(220px,1fr))",gap:6}}>
            {ALL_LOCATIONS.map((l,i)=>{
              const alreadyLabeled=annotations.filter(a=>a.location_name===l.name).length;
              return(
                <div key={i} onClick={()=>setCurrentIdx(i)}
                  style={{padding:"8px 10px",borderRadius:6,cursor:"pointer",border:`1px solid ${i===currentIdx?CYAN:BORDER}`,background:i===currentIdx?`${CYAN}0A`:BG,transition:"all .15s"}}>
                  <div style={{display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                    <div style={{...ss,fontSize:11,fontWeight:i===currentIdx?600:400,color:i===currentIdx?CYAN:TEXT}}>{l.name}</div>
                    {alreadyLabeled>0&&<div style={{...sm,fontSize:9,color:GREEN}}>ÃƒÂ¢Ã…â€œÃ¢â‚¬Å“ {alreadyLabeled}</div>}
                  </div>
                  <div style={{...sm,fontSize:9,color:l.type==="mining"?RED:GREEN,marginTop:2}}>{l.type}</div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Review Queue ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Two-Reviewer System for Uncertain Labels */}
        {annotations.filter(a=>a.label==="uncertain"&&!a.reviewed_by).length>0&&(
          <div className="card" style={{marginBottom:16,borderColor:`rgba(148,163,184,.4)`}}>
            <div className="section-label" style={{color:"#94A3B8"}}>Review Queue ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Uncertain Labels Awaiting Second Reviewer</div>
            <div style={{...ss,fontSize:12,color:TEXT2,marginBottom:12,lineHeight:1.6}}>
              The following locations were marked uncertain by the first annotator. A second reviewer must give them a final label before they enter the training dataset (Professor Nimbe's requirement #3).
            </div>
            {annotations.filter(a=>a.label==="uncertain"&&!a.reviewed_by).map(a=>(
              <div key={a.id} className="card" style={{padding:"10px 12px",marginBottom:8,background:BG}}>
                <div style={{display:"flex",justifyContent:"space-between",marginBottom:6,flexWrap:"wrap",gap:6}}>
                  <div>
                    <div style={{...ss,fontSize:12,fontWeight:600,color:TEXT}}>{a.location_name}</div>
                    <div style={{...sm,fontSize:9,color:MUTED,marginTop:2}}>Marked uncertain by: {a.annotator} on {a.annotated_at?.split('T')[0]}</div>
                  </div>
                  <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
                    <div style={{...sm,fontSize:10,color:MUTED}}>NDVI: <b style={{color:TEXT}}>{a.ndvi_mean}</b></div>
                    <div style={{...sm,fontSize:10,color:MUTED}}>BSI: <b style={{color:TEXT}}>{a.bsi_mean}</b></div>
                    <div style={{...sm,fontSize:10,color:MUTED}}>Gap: <b style={{color:TEXT}}>{a.degradation_gap}</b></div>
                    <div style={{...sm,fontSize:10,color:MUTED}}>Mining Score: <b style={{color:a.mining_score>50?RED:GREEN}}>{a.mining_score}</b></div>
                  </div>
                </div>
                <div style={{...sm,fontSize:9,color:MUTED,marginBottom:6}}>SECOND REVIEWER FINAL LABEL:</div>
                <div style={{display:"flex",gap:6,flexWrap:"wrap"}}>
                  {LABELS.filter(l=>l.key!=="uncertain").map(l=>(
                    <button key={l.key} onClick={()=>{
                      const reviewerName=window.prompt("Enter your name as second reviewer:",annotatorName);
                      if(!reviewerName||reviewerName===a.annotator){
                        if(reviewerName===a.annotator)alert("Second reviewer must be different from the first annotator");
                        return;
                      }
                      const updated=annotations.map(x=>x.id===a.id?{...x,label:l.key,original_label:"uncertain",reviewed_by:reviewerName,reviewed_at:new Date().toISOString()}:x);
                      saveAnnotations(updated);
                    }}
                      style={{padding:"6px 12px",borderRadius:5,border:`1px solid ${l.color}`,background:`${l.color}14`,color:l.color,fontSize:11,fontWeight:600,cursor:"pointer",fontFamily:"Inter,sans-serif"}}>
                      {l.label}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Export section */}
        <div className="card" style={{borderColor:`rgba(16,185,129,.3)`}}>
          <div className="section-label">Export Dataset for Google Colab Training</div>
          <div style={{...ss,fontSize:12,color:TEXT2,marginBottom:12,lineHeight:1.6}}>
            When you have labeled enough locations, export the dataset as a CSV file. Upload it to Google Colab to train the machine learning model.
          </div>
          <div style={{display:"flex",gap:8,flexWrap:"wrap",marginBottom:total>0?12:0}}>
            <button className="btn-primary btn" onClick={exportCSV} disabled={total===0}>
              Export {total} Annotations as CSV
            </button>
            {total>0&&<button className="btn-danger btn" onClick={clearAnnotations}>Clear All</button>}
          </div>
          {total>0&&(
            <div style={{...sm,fontSize:10,color:MUTED,lineHeight:1.7}}>
              Dataset contains {total} labeled locations Ãƒâ€šÃ‚Â· {counts.mining||0} mining Ãƒâ€šÃ‚Â· {counts.forest||0} forest Ãƒâ€šÃ‚Â· {counts.water||0} water Ãƒâ€šÃ‚Â· {counts.farmland||0} farmland Ãƒâ€šÃ‚Â· {counts.settlement||0} settlement
            </div>
          )}
          {total===0&&<div style={{...sm,fontSize:11,color:MUTED}}>Start labeling locations above to build your training dataset.</div>}
        </div>

        {/* Instructions */}
        <div className="card" style={{marginTop:16}}>
          <div className="section-label">How To Use This Tool</div>
          {[
            ["1","Load","Each location automatically loads its live Sentinel-2 satellite data from Google Earth Engine. Wait for the spectral values to appear."],
            ["2","Read the data","Look at the NDVI, BSI, and Degradation Gap values. High BSI + low NDVI + high degradation gap = likely mining."],
            ["3","Label","Click the correct label button. The suggested label is shown but you make the final decision based on the satellite data and your knowledge of the location."],
            ["4","Repeat","Work through all locations. You can revisit any location by clicking it in the list below. Aim for at least 100 mining examples and 100 non-mining examples."],
            ["5","Export","When you have 200-500 labels, export the CSV and upload it to Google Colab to train the model."],
          ].map(([n,title,desc])=>(
            <div key={n} style={{display:"flex",gap:12,marginBottom:10,alignItems:"flex-start"}}>
              <div style={{width:24,height:24,borderRadius:6,background:`${CYAN}14`,border:`1px solid ${CYAN}33`,display:"flex",alignItems:"center",justifyContent:"center",flexShrink:0}}>
                <span style={{...sm,fontSize:11,fontWeight:600,color:CYAN}}>{n}</span>
              </div>
              <div>
                <div style={{...ss,fontSize:12,fontWeight:600,color:TEXT,marginBottom:2}}>{title}</div>
                <div style={{...ss,fontSize:11,color:MUTED,lineHeight:1.5}}>{desc}</div>
              </div>
            </div>
          ))}
        </div>

        <div style={{height:40}}/>
      </div>
    </div>
  );
}

// ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ CNN TILES TAB ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬ÃƒÂ¢Ã¢â‚¬ÂÃ¢â€šÂ¬
function CNNTilesTab(){
  const ss={fontFamily:FB};
  const sm={fontFamily:FB};
  const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";

  const LABELS=[
    {key:"mining",label:"Mining",color:"#EF4444",desc:"Illegal mining pit or excavation"},
    {key:"not_mining",label:"Not Mining",color:"#22C55E",desc:"Forest, farmland, water or settlement"},
    {key:"uncertain",label:"Uncertain",color:"#94A3B8",desc:"Needs a second reviewer; excluded from training"},
  ];

  const SAMPLE_LOCATIONS=[
    {name:"Tarkwa (Confirmed Mining)",lat:5.31,lng:-1.99},
    {name:"Obuasi (Confirmed Mining)",lat:6.20,lng:-1.68},
    {name:"Prestea (Confirmed Mining)",lat:5.43,lng:-2.14},
    {name:"Bogoso (Confirmed Mining)",lat:5.54,lng:-2.07},
    {name:"Lawra (Clean - Upper West)",lat:10.63,lng:-2.91},
    {name:"Kakum National Park",lat:5.35,lng:-1.38},
    {name:"Mole National Park",lat:9.27,lng:-1.85},
    {name:"Lake Volta (Yeji)",lat:8.21,lng:-0.66},
    {name:"Accra (Settlement)",lat:5.56,lng:-0.21},
    {name:"Kumasi (Settlement)",lat:6.69,lng:-1.62},
  ];

  const [stats,setStats]=useState({total:0,mining:0,not_mining:0,uncertain:0});
  const [trainingStatus,setTrainingStatus]=useState(null);
  const [reviewItems,setReviewItems]=useState([]); const [auditLoading,setAuditLoading]=useState(false);
  const [loading,setLoading]=useState(false);
  const [currentLoc,setCurrentLoc]=useState(null);
  const [tileData,setTileData]=useState(null);
  const [tileImage,setTileImage]=useState(null);
  const [annotatorName,setAnnotatorName]=useState("Maxwell");
  const [saving,setSaving]=useState(false);
  const [message,setMessage]=useState("");
  const [mode,setMode]=useState("known");

  useEffect(()=>{getTileStats().then(s=>setStats(s));fetch(BACKEND+"/training/status").then(r=>r.json()).then(setTrainingStatus).catch(()=>{});},[]);

  const generateRandom=()=>{
    const lat=4.7+Math.random()*6.4;
    const lng=-3.2+Math.random()*4.3;
    return {
      name:`Random (${lat.toFixed(3)}Ãƒâ€šÃ‚Â°N, ${lng.toFixed(3)}Ãƒâ€šÃ‚Â°E)`,
      lat,
      lng,
    };
  };

  const loadRealSatelliteImage=async(loc)=>{
    const r=await fetch(BACKEND+"/gee-thumbnail",{method:"POST",headers:{"Content-Type":"application/json","Accept":"application/json"},body:JSON.stringify({lat:loc.lat,lng:loc.lng,radius:1200})});
    const contentType=(r.headers.get("content-type")||"").toLowerCase();
    if(!contentType.includes("application/json")){
      const raw=await r.text();
      throw new Error(`Thumbnail endpoint returned ${r.status} ${contentType||"non-JSON response"}. Restart the backend after applying the patch.`);
    }
    const d=await r.json();
    const imageSource=d.data_url||d.thumbnail_url;
    if(!r.ok||!imageSource) throw new Error(d.error||"Satellite thumbnail unavailable");
    setTileImage(imageSource);
    return d;
  };

  const loadTile=async(loc)=>{
    setCurrentLoc(loc);setTileData(null);setTileImage(null);setMessage("");setLoading(true);
    try{
      const r=await fetch(BACKEND+"/detect-live",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({lat:loc.lat,lng:loc.lng,name:loc.name,radius:1})});
      const d=await r.json();
      if(!d||d._error){setMessage("No data ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â try another location");setLoading(false);return;}
      setTileData(d);
      try{await loadRealSatelliteImage(loc);}catch(imgErr){setMessage("Satellite measurements loaded, but real image tile could not be fetched: "+imgErr.message);}
    }catch(e){setMessage("Error: "+e.message);}
    finally{setLoading(false);}
  };

  const handleLabel=async(labelKey)=>{
    if(!tileData||!currentLoc)return;
    setSaving(true);
    try{
      const tile={
        annotator:annotatorName,
        location_name:currentLoc.name,
        lat:currentLoc.lat,
        lng:currentLoc.lng,
        label:labelKey,
        source:mode==="random"?"random_sample":"known_location",
        satellite_date:tileData.imagery?.current_image_date||"",
        ndvi:tileData.satellite_indices?.ndvi_mean||0,
        bsi:tileData.satellite_indices?.bsi_mean||0,
        mndwi:tileData.satellite_indices?.mndwi_mean||0,
        iron_oxide:tileData.satellite_indices?.iron_oxide_ratio||0,
        deg_gap:(tileData.satellite_indices?.ndvi_mean||0)-(tileData.satellite_indices?.ndvi_p10||0),
        tile_image:tileImage,
      };
      const result=await saveCNNTile(tile);
      if(result.success){
        setMessage(labelKey==="uncertain"?"Saved for second review ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â excluded from training":"Verified label saved. Training queue updated.");
        getTileStats().then(s=>setStats(s));
        try{
          const tr=await fetch(BACKEND+"/training/annotation",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({label:labelKey,tile_image:tileImage,lat:currentLoc.lat,lng:currentLoc.lng,location_name:currentLoc.name,annotator:annotatorName,satellite_date:tileData.imagery?.current_image_date||""})});
          const tj=await tr.json(); if(tj.training)setTrainingStatus(tj.training);
        }catch(e){}
        setTimeout(()=>{
          if(mode==="random")loadTile(generateRandom());
          else{
            const idx=SAMPLE_LOCATIONS.findIndex(l=>l.name===currentLoc.name);
            loadTile(SAMPLE_LOCATIONS[(idx+1)%SAMPLE_LOCATIONS.length]);
          }
        },1000);
      }else{setMessage("Error: "+result.error);}
    }catch(e){setMessage("Error: "+e.message);}
    finally{setSaving(false);}
  };

  const auditExistingAnnotations=async()=>{
    setAuditLoading(true);setMessage("");
    try{
      const rows=await getCNNTiles(1000); const flagged=[];
      for(const t of rows.slice(0,250)){
        if(t.label==="uncertain"){flagged.push({...t,review_reason:"Human marked uncertain"});continue;}
        if(!["mining","not_mining"].includes(t.label))continue;
        const ndvi=Number(t.ndvi||0), gap=Number(t.deg_gap||0);
        const body={ndvi_mean:ndvi,ndvi_p10:ndvi-gap,bsi_mean:Number(t.bsi||0),mndwi_mean:Number(t.mndwi||0),iron_oxide_ratio:Number(t.iron_oxide||1)};
        try{
          const r=await fetch(BACKEND+"/model-comparison/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}); const d=await r.json();
          const expected=t.label==="mining"?"MINING":"NOT MINING";
          if(d.consensus?.classification&&d.consensus.classification!==expected) flagged.push({...t,review_reason:`Human ${expected}; current multi-model consensus ${d.consensus.classification}`,consensus:d.consensus});
        }catch(e){}
      }
      setReviewItems(flagged);setMessage(`Review audit complete: ${flagged.length} of ${Math.min(rows.length,250)} checked annotations need review.`);
    }catch(e){setMessage("Audit error: "+e.message);}finally{setAuditLoading(false);}
  };

  const target=1000;
  const progress=Math.min(100,Math.round((stats.total/target)*100));

  return(
    <div className="tab-content" style={{background:BG}}>
      <div className="tab-inner" style={{margin:"0 auto"}}>
        <div style={{marginBottom:20}}>
          <div style={{...ss,fontSize:18,fontWeight:700,color:TEXT,marginBottom:4}}>Training & Annotation</div>
          <div style={{...sm,fontSize:9,color:MUTED,letterSpacing:".1em",textTransform:"uppercase"}}>Human-verified Sentinel-2 tiles Ãƒâ€šÃ‚Â· uncertain cases are held for review Ãƒâ€šÃ‚Â· automatic retraining after verified batches</div>
        </div>

        <div className="card" style={{marginBottom:16}}>
          <div className="section-label">Verified Tile Dataset (Target: 1,000)</div>
          <div style={{display:"flex",justifyContent:"space-between",marginBottom:8}}>
            <div style={{...sm,fontSize:13,color:CYAN,fontWeight:600}}>{stats.firebase_error ? `Firebase error: ${stats.firebase_error}` : `Firebase connected Ã¢â‚¬â€ ${stats.total} tiles`}</div>
            <div style={{...sm,fontSize:11,color:MUTED}}>{target-stats.total} remaining</div>
          </div>
          <div style={{height:8,background:`rgba(59,130,246,.1)`,borderRadius:4,marginBottom:12,overflow:"hidden"}}>
            <div style={{height:"100%",width:`${progress}%`,background:`linear-gradient(90deg,${CYAN},${GREEN})`,borderRadius:4,transition:"width .5s"}}/>
          </div>
          <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:8}}>
            <div style={{background:BG,borderRadius:6,padding:"10px",textAlign:"center",border:`1px solid ${RED}33`}}>
              <div style={{...sm,fontSize:20,fontWeight:700,color:RED}}>{stats.mining}</div>
              <div style={{...sm,fontSize:9,color:MUTED}}>MINING</div>
            </div>
            <div style={{background:BG,borderRadius:6,padding:"10px",textAlign:"center",border:`1px solid ${GREEN}33`}}>
              <div style={{...sm,fontSize:20,fontWeight:700,color:GREEN}}>{stats.not_mining}</div>
              <div style={{...sm,fontSize:9,color:MUTED}}>NOT MINING</div>
            </div>
            <div style={{background:BG,borderRadius:6,padding:"10px",textAlign:"center",border:`1px solid #94A3B833`}}>
              <div style={{...sm,fontSize:20,fontWeight:700,color:"#94A3B8"}}>{stats.uncertain||0}</div>
              <div style={{...sm,fontSize:9,color:MUTED}}>NEEDS REVIEW</div>
            </div>
          </div>
        </div>


        <div className="card" style={{marginBottom:16}}>
          <div className="section-label">Continuous Learning Status</div>
          <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8}}>
            {[
              ["Model version",`v${trainingStatus?.model_version||1}`],
              ["Verified since training",trainingStatus?.since_last_training||0],
              ["Retrain threshold",trainingStatus?.threshold||20],
              ["Status",trainingStatus?.status||"READY"],
            ].map(([l,v])=><div key={l} style={{background:BG,borderRadius:7,padding:"10px"}}><div style={{...sm,fontSize:9,color:MUTED}}>{l}</div><div style={{...ss,fontSize:14,fontWeight:700,color:TEXT,marginTop:3}}>{v}</div></div>)}
          </div>
          <div style={{...sm,fontSize:10,color:MUTED,marginTop:10}}>Only verified Mining / Not Mining labels enter training. Uncertain labels are held for second review. A new CNN is promoted only when validation performance is not worse than the current model.</div>
        </div>
        <div className="card" style={{marginBottom:16}}>
          <div style={{display:"flex",justifyContent:"space-between",gap:10,alignItems:"center",flexWrap:"wrap"}}>
            <div><div className="section-label">Annotation Quality Review</div><div style={{...sm,fontSize:10,color:MUTED}}>Checks earlier human labels against the current independent multi-model consensus after labeling. It flags disagreements; it never overwrites ground truth automatically.</div></div>
            <button className="btn-outline btn btn-sm" onClick={auditExistingAnnotations} disabled={auditLoading}>{auditLoading?"Checking...":"Audit Existing Labels"}</button>
          </div>
          {reviewItems.length>0&&<div style={{marginTop:10,maxHeight:180,overflowY:"auto"}}>{reviewItems.slice(0,30).map((r,i)=><div key={r.id||i} style={{padding:"8px 10px",background:BG,borderRadius:6,marginBottom:5,border:`1px solid ${AMBER}33`}}><div style={{...ss,fontSize:11,fontWeight:600,color:TEXT}}>{r.location_name||"Annotated tile"}</div><div style={{...sm,fontSize:9,color:AMBER,marginTop:2}}>{r.review_reason}</div></div>)}</div>}
        </div>

        <div className="card" style={{marginBottom:16,display:"flex",gap:8,flexWrap:"wrap",alignItems:"center"}}>
          <div style={{...sm,fontSize:10,color:MUTED}}>ANNOTATOR</div>
          <input className="input" value={annotatorName} onChange={e=>setAnnotatorName(e.target.value)} style={{maxWidth:160}}/>
          <button onClick={()=>{setMode("known");loadTile(SAMPLE_LOCATIONS[0]);}} style={{flex:1,padding:"8px",borderRadius:6,border:`1px solid ${mode==="known"?CYAN:BORDER}`,background:mode==="known"?`${CYAN}14`:"transparent",color:mode==="known"?CYAN:MUTED,cursor:"pointer",fontFamily:ss.fontFamily,fontSize:12}}>Known Locations</button>
          <button onClick={()=>{setMode("random");loadTile(generateRandom());}} style={{flex:1,padding:"8px",borderRadius:6,border:`1px solid ${mode==="random"?PURPLE:BORDER}`,background:mode==="random"?`${PURPLE}14`:"transparent",color:mode==="random"?PURPLE:MUTED,cursor:"pointer",fontFamily:ss.fontFamily,fontSize:12}}>Random Ghana</button>
          {currentLoc&&<button onClick={()=>loadTile(mode==="random"?generateRandom():currentLoc)} style={{padding:"8px 12px",borderRadius:6,border:`1px solid ${BORDER}`,background:"transparent",color:MUTED,cursor:"pointer",fontFamily:ss.fontFamily,fontSize:12}}>Skip</button>}
        </div>

        {currentLoc&&(
          <div className="card" style={{marginBottom:16,borderColor:`${CYAN}44`}}>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:12}}>
              <div>
                <div style={{...sm,fontSize:9,color:MUTED,marginBottom:4}}>CURRENT LOCATION</div>
                <div style={{...ss,fontSize:14,fontWeight:700,color:TEXT}}>{currentLoc.name}</div>
                <div style={{...sm,fontSize:10,color:MUTED}}>{currentLoc.lat?.toFixed(3)}Ãƒâ€šÃ‚Â°N, {currentLoc.lng?.toFixed(3)}Ãƒâ€šÃ‚Â°E</div>
              </div>
              {tileData?.imagery?.current_image_date&&<div style={{...sm,fontSize:9,color:GREEN}}>ÃƒÂ¢Ã¢â‚¬â€Ã‚Â SENTINEL-2 Ãƒâ€šÃ‚Â· {tileData.imagery.current_image_date}</div>}
            </div>

{loading&&<div style={{...ss,fontSize:12,color:AMBER,marginBottom:12}}>Loading satellite tile...</div>}
            {tileImage&&!loading&&(
              <div style={{marginBottom:12}}>
                <div style={{...sm,fontSize:9,color:MUTED,marginBottom:6}}>REAL SENTINEL-2 FALSE-COLOUR TILE (B8 / B4 / B3)</div>
                <div style={{display:"flex",gap:12,alignItems:"flex-start"}}>
                  <img src={tileImage} alt="Sentinel-2 satellite tile" style={{width:160,height:160,borderRadius:6,border:`1px solid ${BORDER}`}}/>
                  <div style={{flex:1}}>
                    <div style={{...sm,fontSize:9,color:MUTED,marginBottom:8}}>SATELLITE DATA (Sentinel-2)</div>
                    {[
                      ["NDVI",tileData?.satellite_indices?.ndvi_mean,v=>v>0.5?GREEN:v>0.3?AMBER:RED],
                      ["BSI",tileData?.satellite_indices?.bsi_mean,v=>v>0.1?RED:GREEN],
                      ["Iron Oxide",tileData?.satellite_indices?.iron_oxide_ratio,v=>v>1.5?RED:GREEN],
                      ["Deg Gap",(tileData?.satellite_indices?.ndvi_mean||0)-(tileData?.satellite_indices?.ndvi_p10||0),v=>v>0.3?RED:GREEN],
                      ["MNDWI",tileData?.satellite_indices?.mndwi_mean,v=>v>0?CYAN:MUTED],
                    ].map(([label,val,colorFn])=>(
                      <div key={label} style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
                        <div style={{...sm,fontSize:10,color:MUTED}}>{label}</div>
                        <div style={{...sm,fontSize:10,fontWeight:600,color:colorFn(val||0)}}>{Math.round((val||0)*1000)/1000}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {tileData&&!loading&&(
              <>
                <div style={{...sm,fontSize:9,color:MUTED,marginBottom:8}}>SELECT LABEL:</div>
                <div style={{display:"flex",gap:8}}>
                  {LABELS.map(l=>(
                    <button key={l.key} onClick={()=>handleLabel(l.key)} disabled={saving}
                      style={{flex:1,padding:"14px 8px",borderRadius:7,border:`2px solid ${l.color}`,background:`${l.color}14`,color:l.color,fontSize:14,fontWeight:700,cursor:saving?"not-allowed":"pointer",fontFamily:ss.fontFamily,opacity:saving?0.5:1}}>
                      {l.label}
                      <div style={{fontSize:10,fontWeight:400,opacity:.8,marginTop:2}}>{l.desc}</div>
                    </button>
                  ))}
                </div>
              </>
            )}
{message&&<div style={{...ss,fontSize:11,color:message.toLowerCase().includes("error")?RED:GREEN,marginTop:8}}>{message}</div>}
          </div>
        )}

        {mode==="known"&&(
          <div className="card" style={{marginBottom:16}}>
            <div className="section-label">Known Locations</div>
            <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(200px,1fr))",gap:6}}>
              {SAMPLE_LOCATIONS.map((loc,i)=>(
                <div key={i} onClick={()=>loadTile(loc)} style={{padding:"8px 10px",borderRadius:6,cursor:"pointer",border:`1px solid ${currentLoc?.name===loc.name?CYAN:BORDER}`,background:currentLoc?.name===loc.name?`${CYAN}0A`:BG}}>
                  <div style={{...ss,fontSize:11,color:currentLoc?.name===loc.name?CYAN:TEXT}}>{loc.name}</div>
<div style={{...sm,fontSize:9,color:MUTED}}>{loc.lat.toFixed(2)} N, {loc.lng.toFixed(2)} E</div>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="card">
          <div className="section-label">CNN Tile Workflow</div>
          {[
            ["1","Load","Select a location. System pulls live Sentinel-2 data and generates a false-colour image."],
            ["2","View","Red tones = bare soil/mining. Green = forest. Blue = water. MLP gives instant prediction."],
            ["3","Label","Click Mining or Not Mining. Label saved directly to Firebase Firestore."],
            ["4","Train","At 1,000 tiles, download from Firebase and train CNN on Google Colab with GPU."],
          ].map(([n,title,desc])=>(
            <div key={n} style={{display:"flex",gap:10,marginBottom:10,alignItems:"flex-start"}}>
              <div style={{width:24,height:24,borderRadius:6,background:`${CYAN}14`,border:`1px solid ${CYAN}33`,display:"flex",alignItems:"center",justifyContent:"center",flexShrink:0}}>
                <span style={{...sm,fontSize:11,fontWeight:700,color:CYAN}}>{n}</span>
              </div>
              <div>
                <div style={{...ss,fontSize:12,fontWeight:600,color:TEXT,marginBottom:2}}>{title}</div>
                <div style={{...ss,fontSize:11,color:MUTED,lineHeight:1.5}}>{desc}</div>
              </div>
            </div>
          ))}
        </div>
        <div style={{height:40}}/>
      </div>
    </div>
  );
}

function ModelResultsTab({latestComparison}){
  const top=STAGE_B_RESULTS[0];
  const xgb=STAGE_B_RESULTS[1];

  return(
    <div className="tab-content">
      <div className="tab-inner" style={{maxWidth:1180,paddingBottom:40}}>

        {/* PAGE HEADER */}
        <div style={{marginBottom:24}}>
          <div style={{
            fontFamily:FM,
            fontSize:10,
            color:CYAN,
            letterSpacing:".12em",
            textTransform:"uppercase",
            marginBottom:8
          }}>
TerraGuard AI RESEARCH VALIDATION - STAGE-B
          </div>

          <div style={{
            fontFamily:FH,
            fontSize:30,
            fontWeight:700,
            color:TEXT,
            letterSpacing:"-.035em",
            lineHeight:1.18
          }}>
            Mining Disturbance Model Validation
          </div>

          <div style={{
            fontFamily:FB,
            fontSize:14,
            color:MUTED,
            marginTop:8,
            lineHeight:1.7,
            maxWidth:820
          }}>
            Site-disjoint evaluation of classical, deep-learning,
            quantum-simulated and hybrid models using date-matched
            Sentinel-2 observations from Ghana.
          </div>
        </div>


        {/* RESEARCH EVIDENCE STRIP */}
        <div style={{
          display:"grid",
          gridTemplateColumns:"repeat(auto-fit,minmax(145px,1fr))",
          gap:10,
          marginBottom:18
        }}>

          {[
            ["Observations",STAGE_B_SUMMARY.observations,"Temporal Sentinel-2 records"],
["Spatial sites",STAGE_B_SUMMARY.spatialSites,"4 mining - 5 control"],
            ["Mining class",STAGE_B_SUMMARY.mining,"Positive observations"],
            ["Control class",STAGE_B_SUMMARY.notMining,"Not-mining observations"],
            ["Image chips",STAGE_B_SUMMARY.sentinelChips,"Exact date/image matches"],
            ["Leakage check",STAGE_B_SUMMARY.leakage,"Site-disjoint folds"]
          ].map(([label,value,sub])=>(
            <div key={label} style={{
              background:PANEL,
              border:`1px solid ${BORDER}`,
              borderRadius:10,
              padding:"13px 14px",
              minHeight:82
            }}>
              <div style={{
                fontFamily:FM,
                fontSize:9,
                color:MUTED,
                textTransform:"uppercase",
                letterSpacing:".08em"
              }}>
                {label}
              </div>

              <div style={{
                fontFamily:FH,
                fontSize:22,
                fontWeight:700,
                color:label==="Leakage check"?GREEN:TEXT,
                marginTop:6,
                lineHeight:1
              }}>
                {value}
              </div>

              <div style={{
                fontFamily:FB,
                fontSize:10,
                color:MUTED,
                marginTop:6
              }}>
                {sub}
              </div>
            </div>
          ))}
        </div>


        {/* PRIMARY FINDINGS */}
        <div style={{
          display:"grid",
          gridTemplateColumns:"repeat(auto-fit,minmax(300px,1fr))",
          gap:12,
          marginBottom:18
        }}>

          <div style={{
            background:`linear-gradient(145deg,${PURPLE}12,${PANEL})`,
            border:`1px solid ${PURPLE}55`,
            borderRadius:12,
            padding:20
          }}>
            <div style={{
              fontFamily:FM,
              fontSize:9,
              color:PURPLE,
              textTransform:"uppercase",
              letterSpacing:".1em"
            }}>
              Strongest overall discrimination
            </div>

            <div style={{
              display:"flex",
              justifyContent:"space-between",
              gap:16,
              marginTop:10,
              alignItems:"flex-start"
            }}>
              <div>
                <div style={{
                  fontFamily:FH,
                  fontSize:20,
                  fontWeight:700,
                  color:TEXT
                }}>
                  Variational Quantum Classifier
                </div>

                <div style={{
                  fontFamily:FB,
                  fontSize:11,
                  color:MUTED,
                  marginTop:4
                }}>
                  4-qubit simulated variational circuit
                </div>
              </div>

              <Tag label="Best F1 / AUC" color={PURPLE}/>
            </div>

            <div style={{
              display:"grid",
              gridTemplateColumns:"repeat(4,1fr)",
              gap:8,
              marginTop:18
            }}>
              {[
                ["Accuracy",top.accuracy],
                ["Recall",top.recall],
                ["F1",top.f1],
                ["AUC",top.auc]
              ].map(([l,v])=>(
                <div key={l} style={{
                  background:BG,
                  borderRadius:8,
                  padding:"10px 8px"
                }}>
                  <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>{l}</div>
                  <div style={{
                    fontFamily:FH,
                    fontSize:17,
                    fontWeight:700,
                    color:PURPLE,
                    marginTop:3
                  }}>
                    {v}%
                  </div>
                </div>
              ))}
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:11,
              color:TEXT2,
              lineHeight:1.65,
              marginTop:14
            }}>
              Correctly identified 15 of 17 mining observations.
              Two mining observations were missed.
            </div>
          </div>


          <div style={{
            background:`linear-gradient(145deg,${AMBER}10,${PANEL})`,
            border:`1px solid ${AMBER}55`,
            borderRadius:12,
            padding:20
          }}>
            <div style={{
              fontFamily:FM,
              fontSize:9,
              color:AMBER,
              textTransform:"uppercase",
              letterSpacing:".1em"
            }}>
              Strongest false-alarm control
            </div>

            <div style={{
              display:"flex",
              justifyContent:"space-between",
              gap:16,
              marginTop:10,
              alignItems:"flex-start"
            }}>
              <div>
                <div style={{
                  fontFamily:FH,
                  fontSize:20,
                  fontWeight:700,
                  color:TEXT
                }}>
                  XGBoost
                </div>

                <div style={{
                  fontFamily:FB,
                  fontSize:11,
                  color:MUTED,
                  marginTop:4
                }}>
                  Gradient-boosted decision trees
                </div>
              </div>

              <Tag label="Best precision" color={AMBER}/>
            </div>

            <div style={{
              display:"grid",
              gridTemplateColumns:"repeat(4,1fr)",
              gap:8,
              marginTop:18
            }}>
              {[
                ["Accuracy",xgb.accuracy],
                ["Precision",xgb.precision],
                ["Specificity",xgb.specificity],
                ["AUC",xgb.auc]
              ].map(([l,v])=>(
                <div key={l} style={{
                  background:BG,
                  borderRadius:8,
                  padding:"10px 8px"
                }}>
                  <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>{l}</div>
                  <div style={{
                    fontFamily:FH,
                    fontSize:17,
                    fontWeight:700,
                    color:AMBER,
                    marginTop:3
                  }}>
                    {v}%
                  </div>
                </div>
              ))}
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:11,
              color:TEXT2,
              lineHeight:1.65,
              marginTop:14
            }}>
              Produced only two false positives, giving the highest
              precision and specificity in the Stage-B benchmark.
            </div>
          </div>
        </div>


        {/* COMPLETE TABLE */}
        <div style={{
          background:PANEL,
          border:`1px solid ${BORDER}`,
          borderRadius:12,
          overflow:"hidden",
          marginBottom:18
        }}>

          <div style={{
            padding:"16px 18px",
            borderBottom:`1px solid ${BORDER}`
          }}>
            <div style={{
              fontFamily:FH,
              fontSize:16,
              fontWeight:700,
              color:TEXT
            }}>
              Complete Model Comparison
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:11,
              color:MUTED,
              marginTop:4
            }}>
              Same Stage-B site-disjoint experimental design.
              Higher values are better.
            </div>
          </div>

          <div style={{overflowX:"auto"}}>
            <table style={{
              width:"100%",
              borderCollapse:"collapse",
              minWidth:850
            }}>
              <thead>
                <tr style={{background:BG}}>
                  {[
                    "Rank",
                    "Model",
                    "Family",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "Specificity",
                    "F1",
                    "AUC"
                  ].map(h=>(
                    <th key={h} style={{
                      padding:"11px 12px",
                      textAlign:h==="Model"||h==="Family"?"left":"right",
                      fontFamily:FM,
                      fontSize:9,
                      color:MUTED,
                      fontWeight:500,
                      letterSpacing:".05em",
                      textTransform:"uppercase",
                      borderBottom:`1px solid ${BORDER}`
                    }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {STAGE_B_RESULTS.map((m,i)=>(
                  <tr key={m.key} style={{
                    borderBottom:`1px solid ${BORDER2}`,
                    background:i===0?`${PURPLE}08`:"transparent"
                  }}>
                    <td style={{
                      padding:"12px",
                      textAlign:"right",
                      fontFamily:FM,
                      fontSize:11,
                      color:i===0?PURPLE:MUTED
                    }}>
                      {i+1}
                    </td>

                    <td style={{padding:"12px"}}>
                      <div style={{
                        fontFamily:FH,
                        fontSize:12,
                        fontWeight:600,
                        color:m.color
                      }}>
                        {m.short}
                      </div>

                      <div style={{
                        fontFamily:FB,
                        fontSize:9,
                        color:MUTED,
                        marginTop:2
                      }}>
                        {m.name}
                      </div>
                    </td>

                    <td style={{
                      padding:"12px",
                      fontFamily:FB,
                      fontSize:10,
                      color:TEXT2
                    }}>
                      {m.family}
                    </td>

                    {[
                      m.accuracy,
                      m.precision,
                      m.recall,
                      m.specificity,
                      m.f1,
                      m.auc
                    ].map((v,j)=>(
                      <td key={j} style={{
                        padding:"12px",
                        textAlign:"right",
                        fontFamily:FM,
                        fontSize:11,
                        color:
                          (j===4&&i===0) ||
                          (j===5&&i===0)
                          ?PURPLE
                          :TEXT2,
                        fontWeight:
                          (j===4&&i===0) ||
                          (j===5&&i===0)
                          ?600
                          :400
                      }}>
                        {v.toFixed(2)}%
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>


        {/* METHODOLOGY */}
        <div style={{
          display:"grid",
          gridTemplateColumns:"repeat(auto-fit,minmax(300px,1fr))",
          gap:12,
          marginBottom:18
        }}>

          <div className="card" style={{marginBottom:0}}>
            <div style={{
              fontFamily:FM,
              fontSize:9,
              color:CYAN,
              textTransform:"uppercase",
              letterSpacing:".08em",
              marginBottom:8
            }}>
              Evaluation protocol
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:12,
              color:TEXT2,
              lineHeight:1.75
            }}>
              <b style={{color:TEXT}}>Features:</b> NDVI, BSI, MNDWI,
              Iron Oxide Ratio and Degradation Gap.<br/>

              <b style={{color:TEXT}}>Split:</b> 4-fold
              StratifiedGroupKFold using site ID as the grouping
              variable.<br/>

              <b style={{color:TEXT}}>Leakage control:</b> no site
              appears in both training and test data within a fold.<br/>

              <b style={{color:TEXT}}>Images:</b> 37 exact
              date/image-matched Sentinel-2 false-colour chips.
            </div>
          </div>


          <div className="card" style={{marginBottom:0}}>
            <div style={{
              fontFamily:FM,
              fontSize:9,
              color:PURPLE,
              textTransform:"uppercase",
              letterSpacing:".08em",
              marginBottom:8
            }}>
              Quantum implementation
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:12,
              color:TEXT2,
              lineHeight:1.75
            }}>
              VQC and hybrid models use a
              <b style={{color:TEXT}}> four-qubit state-vector simulation</b>
              with angle encoding and entangling operations.
              Execution is performed on classical computing hardware.
              No physical quantum computer or quantum speed-up is claimed.
            </div>
          </div>
        </div>


        {/* RESEARCH INTERPRETATION */}
        <div style={{
          background:"#0B1724",
          border:`1px solid ${BORDER}`,
          borderLeft:`3px solid ${CYAN}`,
          borderRadius:10,
          padding:"15px 17px",
          marginBottom:18
        }}>
          <div style={{
            fontFamily:FH,
            fontSize:14,
            fontWeight:700,
            color:TEXT,
            marginBottom:6
          }}>
            Research interpretation
          </div>

          <div style={{
            fontFamily:FB,
            fontSize:12,
            color:TEXT2,
            lineHeight:1.75
          }}>
            VQC achieved the strongest F1-score and AUC in this
            Stage-B experiment, while XGBoost achieved the strongest
            precision and specificity. These findings support further
            investigation of the quantum-inspired approach, but the
            current nine-site dataset is not sufficient to claim a
            general quantum advantage.
          </div>
        </div>


        {/* LIMITATIONS */}
        <div style={{
          background:`${AMBER}08`,
          border:`1px solid ${AMBER}35`,
          borderRadius:10,
          padding:"15px 17px",
          marginBottom:18
        }}>
          <div style={{
            fontFamily:FM,
            fontSize:9,
            color:AMBER,
            textTransform:"uppercase",
            letterSpacing:".08em",
            marginBottom:7
          }}>
            Research boundary
          </div>

          <div style={{
            fontFamily:FB,
            fontSize:11,
            color:TEXT2,
            lineHeight:1.7
          }}>
            Stage-B contains 37 temporal observations from nine spatial
            sites; the observations are not 37 independent locations.
            Spectral imagery identifies mining or mining-like land
            disturbance. Determination of legal or illegal status
            requires comparison against authoritative concession,
            licence, protected-area or enforcement records.
          </div>
        </div>


        {latestComparison&&(
          <div style={{
            background:PANEL,
            border:`1px solid ${BORDER}`,
            borderRadius:12,
            padding:18
          }}>
            <div style={{
              fontFamily:FH,
              fontSize:15,
              fontWeight:700,
              color:TEXT,
              marginBottom:3
            }}>
              Latest Live Location
            </div>

            <div style={{
              fontFamily:FB,
              fontSize:11,
              color:MUTED,
              marginBottom:14
            }}>
              Current Sentinel-2 location inference shown separately
              from the frozen Stage-B research benchmark.
            </div>

            <ModelComparisonPanel comparison={latestComparison}/>
          </div>
        )}

      </div>
    </div>
  );
}



function NewMiningAreasTab({detections,setActiveTab,setMapCenter}){
  const rows=Array.isArray(detections)?detections:[];

  return(
    <div className="tab-content" style={{background:BG,overflowY:"auto"}}>
      <div className="tab-inner" style={{margin:"0 auto",maxWidth:1100,padding:20}}>

        <div style={{marginBottom:20}}>
          <div style={{fontFamily:FH,fontSize:22,fontWeight:700,color:TEXT}}>
            Mining Alerts
          </div>
          <div style={{fontFamily:FB,fontSize:12,color:MUTED,marginTop:5,lineHeight:1.6}}>
            New mining locations identified automatically from temporal Sentinel-2 monitoring across Ghana.
          </div>
        </div>

        {rows.length===0&&(
          <Card>
            <div style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.6}}>
              No genuine NEW_MINING transition has been detected yet. TerraGuard AI is monitoring Ghana automatically.
            </div>
          </Card>
        )}

        {rows.length>0&&(
          <div style={{display:"grid",gap:12}}>
            {rows.map((d,i)=>{
              const votes=d.consensus?.mining_vote_pct ?? null;
              const prob=d.mining_probability_pct ?? null;

              return(
                <Card key={`${d.lat}-${d.lng}-${i}`} color={RED+"33"}>
                  <div style={{
                    display:"flex",
                    justifyContent:"space-between",
                    gap:16,
                    alignItems:"flex-start",
                    flexWrap:"wrap"
                  }}>
                    <div style={{flex:1,minWidth:240}}>
                      <div style={{fontFamily:FH,fontSize:16,fontWeight:700,color:TEXT}}>
                        {d.name||"Mining Alert Location"}
                      </div>

                      <div style={{
                        fontFamily:FB,
                        fontSize:11,
                        color:MUTED,
                        marginTop:6,
                        lineHeight:1.7
                      }}>
                        GPS: {Number(d.lat).toFixed(6)}, {Number(d.lng).toFixed(6)}<br/>
                        Satellite date: {d.date||"N/A"}<br/>
                        Consensus: {votes!==null?`${Number(votes).toFixed(2)}% mining votes`:"N/A"}<br/>
                        MLP mining probability: {prob!==null?`${Number(prob).toFixed(2)}%`:"N/A"}
                      </div>
                    </div>

                    <div style={{display:"flex",gap:8,alignItems:"center"}}>
                      <Tag label="MINING ALERT" color={RED}/>

                      <button
                        onClick={()=>{
                          setMapCenter([d.lat,d.lng]);
                          setActiveTab("Map");
                        }}
                        style={{
                          padding:"7px 11px",
                          borderRadius:6,
                          border:`1px solid ${BORDER2}`,
                          background:P2,
                          color:TEXT,
                          fontFamily:FB,
                          fontSize:11
                        }}
                      >
                        View on Map
                      </button>
                    </div>
                  </div>
                </Card>
              );
            })}
          </div>
        )}

      </div>
    </div>
  );
}


function QuantumMLTab({liveDetect}){
  let savedLiveDetect=null;
  try{
    savedLiveDetect=JSON.parse(localStorage.getItem("qgif_last_live_detect")||"null");
  }catch(e){
    savedLiveDetect=null;
  }

  const effectiveLiveDetect=liveDetect||savedLiveDetect;
  const models=effectiveLiveDetect?.final_research_models?.models||{};

  const rows=[
    ["quantum_feature_random_forest","Quantum-Feature Random Forest"],
    ["quantum_feature_xgboost","Quantum-Feature XGBoost"],
    ["vqc","Variational Quantum Classifier"],
    ["quantum_kernel_svm","Quantum Kernel SVM"],
    ["hybrid_quantum_mlp","Hybrid Quantum MLP"],
    ["hybrid_quantum_cnn","Hybrid Quantum CNN"]
  ];

  return(
    <div className="tab-content" style={{background:BG,overflowY:"auto"}}>
      <div className="tab-inner" style={{margin:"0 auto",maxWidth:1100,padding:20}}>

        <div style={{marginBottom:20}}>
          <div style={{fontFamily:FH,fontSize:22,fontWeight:700,color:TEXT}}>
            Quantum Machine Learning
          </div>

          <div style={{
            fontFamily:FB,
            fontSize:12,
            color:MUTED,
            marginTop:5,
            lineHeight:1.6
          }}>
            Quantum and hybrid mining classifiers using classical state-vector simulation.
            No physical quantum hardware or quantum speedup is claimed.
          </div>
        </div>

        {!liveDetect&&(
          <Card>
            <div style={{fontFamily:FB,fontSize:13,color:MUTED,lineHeight:1.6}}>
              Select a location on the Map to run live Sentinel-2 analysis
              and load the quantum-model predictions.
            </div>
          </Card>
        )}

        {liveDetect&&(
          <div style={{
            display:"grid",
            gridTemplateColumns:"repeat(auto-fit,minmax(280px,1fr))",
            gap:12
          }}>
            {rows.map(([key,label])=>{
              const m=models[key];

              if(!m||m.status==="NOT_AVAILABLE"){
                return(
                  <Card key={key}>
                    <div style={{fontFamily:FH,fontSize:15,fontWeight:700,color:TEXT}}>
                      {label}
                    </div>
                    <div style={{
                      fontFamily:FB,
                      fontSize:11,
                      color:MUTED,
                      marginTop:8
                    }}>
                      {m?.message||"No live output available."}
                    </div>
                  </Card>
                );
              }

              const mining=m.prediction==="MINING";
              const prob=
                m.mining_probability_pct ??
                m.probability_pct ??
                null;

              return(
                <Card key={key} color={(mining?RED:GREEN)+"44"}>

                  <div style={{
                    display:"flex",
                    justifyContent:"space-between",
                    alignItems:"flex-start",
                    gap:10
                  }}>
                    <div>
                      <div style={{
                        fontFamily:FH,
                        fontSize:15,
                        fontWeight:700,
                        color:TEXT
                      }}>
                        {label}
                      </div>

                      <div style={{
                        fontFamily:FB,
                        fontSize:10,
                        color:MUTED,
                        marginTop:5,
                        lineHeight:1.5
                      }}>
                        {m.architecture||m.execution||"Quantum/hybrid classifier"}
                      </div>
                    </div>

                    <Tag
                      label={m.prediction||"N/A"}
                      color={mining?RED:GREEN}
                    />
                  </div>

                  <div style={{marginTop:16}}>
                    <Label text={
                      prob!==null
                        ?"MINING PROBABILITY"
                        :"DECISION SCORE"
                    }/>

                    <div style={{
                      fontFamily:FH,
                      fontSize:25,
                      fontWeight:700,
                      color:mining?RED:GREEN
                    }}>
                      {prob!==null
                        ?`${Number(prob).toFixed(2)}%`
                        :m.decision_score!==undefined
                          ?Number(m.decision_score).toFixed(4)
                          :"N/A"
                      }
                    </div>
                  </div>

                  <div style={{
                    marginTop:12,
                    padding:"8px 10px",
                    background:P2,
                    borderRadius:6,
                    fontFamily:FB,
                    fontSize:10,
                    lineHeight:1.5,
                    color:MUTED
                  }}>
                    Execution: {m.execution||"classical state-vector simulation"}
                  </div>

                </Card>
              );
            })}
          </div>
        )}

      </div>
    </div>
  );
}


function MonitoringTab({monitorData,monitorLoading,runMonitor,dashData,dashLoading,loadDash,ghanaMonitorCells=[]}){
  const [email,setEmail]=useState("");
  const [orgName,setOrgName]=useState("");
  const [regStatus,setRegStatus]=useState(null);
  const [regLoading,setRegLoading]=useState(false);
  const [testEmailStatus,setTestEmailStatus]=useState(null);
  const [testEmailLoading,setTestEmailLoading]=useState(false);
  const API="https://qgif-backen.onrender.com";

  const sendTestEmail=async()=>{
    if(!email){alert("Enter your email first");return;}
    setTestEmailLoading(true);setTestEmailStatus(null);
    try{const r=await fetch(API+"/monitoring/test-email",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({email,secret:"qgif-monitor-2026"})});const d=await r.json();setTestEmailStatus(d);}
    catch(e){setTestEmailStatus({status:"ERROR",message:e.message});}
    finally{setTestEmailLoading(false);}
  };
  const registerAlert=async()=>{
    if(!email)return;
    setRegLoading(true);setRegStatus(null);
    try{const r=await fetch(API+"/monitoring/register",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({email,organisation:orgName,regions:["all"],severity_threshold:"WARNING",name:orgName})});const d=await r.json();setRegStatus(d);}
    catch(e){setRegStatus({error:e.message});}
    finally{setRegLoading(false);}
  };
  const SEV_COL={CRITICAL:RED,WARNING:AMBER,WATCH:"#F5C842",IMPROVEMENT:GREEN,INFO:CYAN};
  const SC={CRITICAL:"alert-critical",WARNING:"alert-warning",WATCH:"alert-watch",IMPROVEMENT:"alert-improvement"};
  const ss={fontFamily:FB};
  const sm={fontFamily:FM};
  // Give every automatic monitoring cell a human-readable place.
  const getAutomaticMonitorPlace=(cell)=>{

    // Prefer real reverse-geocoded monitoring data.
    if(cell?.locality){
      return [
        cell.locality,
        cell.district,
        cell.region
      ].filter(Boolean).join(", ");
    }

    if(cell?.district){
      return [
        cell.district,
        cell.region
      ].filter(Boolean).join(", ");
    }

    if(cell?.region){
      return cell.region;
    }

    if(cell?.full_location){
      return cell.full_location;
    }

    // Prefer real reverse-geocoded monitoring data.
    if(cell?.locality){
      return [
        cell.locality,
        cell.district,
        cell.region
      ].filter(Boolean).join(", ");
    }

    if(cell?.district){
      return [
        cell.district,
        cell.region
      ].filter(Boolean).join(", ");
    }

    if(cell?.region){
      return cell.region;
    }

    if(cell?.full_location){
      return cell.full_location;
    }
    const lat=Number(cell?.lat);
    const lng=Number(cell?.lng);

    if(!Number.isFinite(lat)||!Number.isFinite(lng)){
      return cell?.location||"Unknown Ghana location";
    }

    let nearest=null;
    let nearestDistance=Infinity;

    if(Array.isArray(GHANA_TOWNS)){
      GHANA_TOWNS.forEach(town=>{
        const tLat=Number(town?.lat);
        const tLng=Number(town?.lng);

        if(!Number.isFinite(tLat)||!Number.isFinite(tLng)){
          return;
        }

        const d=
          Math.sqrt(
            Math.pow(lat-tLat,2)+
            Math.pow(lng-tLng,2)
          );

        if(d<nearestDistance){
          nearestDistance=d;
          nearest=town;
        }
      });
    }

    if(nearest?.name){
      return nearest.name;
    }

    return `${lat.toFixed(4)}Ãƒâ€šÃ‚Â°N, ${Math.abs(lng).toFixed(4)}Ãƒâ€šÃ‚Â°${lng<0?"W":"E"}`;
  };


  return(
    <div className="tab-content" style={{background:BG}}>
      <div className="tab-inner" style={{margin:"0 auto"}}>

        <div style={{display:"flex",alignItems:"flex-start",justifyContent:"space-between",marginBottom:20,flexWrap:"wrap",gap:10}}>
          <div>
            <div style={{...ss,fontSize:20,color:TEXT,fontWeight:600,marginBottom:4}}>Environmental Monitoring System</div>
            <div style={{...sm,fontSize:10,color:MUTED,letterSpacing:".06em",textTransform:"uppercase"}}>Automatic Sentinel-2 surveillance across 501 Ghana monitoring cells</div>
          </div>
          <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
            <button className="qgif-btn-secondary" onClick={loadDash}>Refresh</button>
            <button className="qgif-btn-primary" onClick={runMonitor} disabled={monitorLoading}>{monitorLoading?"Running...":"Run Check Now"}</button>
          </div>
        </div>

        <div className="qgif-card" style={{marginBottom:16}}>
          <div className="section-label">How It Works</div>
          <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(150px,1fr))",gap:10}}>
            {[["Every 10 Minutes","Processes the next batch of 20 Ghana monitoring cells"],["Checks Sentinel-2","Uses the latest available Earth Engine Sentinel-2 acquisition"],["Detects Change","Compares newer imagery with each cell's previous satellite state"],["Generates Alerts","NEW_MINING only when a newer image changes from NOT_MINING to MINING"]].map(([t,d])=>(
              <div key={t} style={{background:BG,borderRadius:7,padding:"10px 12px"}}>
                <div style={{...ss,fontSize:12,fontWeight:600,color:CYAN,marginBottom:4}}>{t}</div>
                <div style={{...ss,fontSize:11,color:MUTED,lineHeight:1.5}}>{d}</div>
              </div>
            ))}
          </div>
        </div>

        {dashLoading&&<Spinner label="Loading dashboard..."/>}
        {!dashLoading&&dashData&&(
          <div>
            {/* GHANA-WIDE AUTOMATIC DETECTION */}
            <div className="qgif-card" style={{
              marginBottom:18,
              borderColor:"rgba(0,200,160,.35)",
              background:"linear-gradient(135deg,rgba(0,200,160,.06),rgba(0,120,255,.04))"
            }}>

              <div style={{
                display:"flex",
                justifyContent:"space-between",
                alignItems:"center",
                gap:12,
                flexWrap:"wrap",
                marginBottom:14
              }}>

                <div>
                  <div style={{
                    ...ss,
                    fontSize:16,
                    fontWeight:700,
                    color:TEXT
                  }}>
                    Ghana-Wide Automatic Detection
                  </div>

                  <div style={{
                    ...sm,
                    fontSize:9,
                    color:GREEN,
                    marginTop:4,
                    letterSpacing:".08em"
                  }}>
                    LIVE SCHEDULED SENTINEL-2 MONITOR
                  </div>
                </div>

                <div style={{
                  display:"flex",
                  alignItems:"center",
                  gap:7,
                  color:GREEN,
                  ...sm,
                  fontSize:10
                }}>
                  <span style={{
                    width:8,
                    height:8,
                    borderRadius:"50%",
                    background:GREEN,
                    boxShadow:`0 0 10px ${GREEN}`
                  }}/>
                  ACTIVE
                </div>
              </div>

              <div className="stat-grid" style={{marginBottom:14}}>

                {[
                  [
                    "Cells Scanned",
                    `${dashData.cells_scanned||0} / ${dashData.total_ghana_cells||501}`,
                    CYAN
                  ],
                  [
                    "Remaining",
                    dashData.cells_remaining??501,
                    PURPLE
                  ],
                  [
                    "MINING",
                    dashData.mining_cells||0,
                    RED
                  ],
                  [
                    "NOT MINING",
                    dashData.not_mining_cells||0,
                    GREEN
                  ],
                  [
                    "New Mining",
                    dashData.new_mining_alerts||0,
                    AMBER
                  ],
                  [
                    "Recovering",
                    dashData.recovering_cells||0,
                    CYAN
                  ]
                ].map(([l,v,c])=>(
                  <div key={l} className="stat-box">
                    <div className="stat-label">{l}</div>
                    <div className="stat-value" style={{
                      color:c,
                      fontSize:18
                    }}>
                      {v}
                    </div>
                  </div>
                ))}

              </div>

              <div style={{
                display:"grid",
                gridTemplateColumns:"repeat(auto-fit,minmax(180px,1fr))",
                gap:8
              }}>

                <div style={{
                  background:BG,
                  border:`1px solid ${BORDER}`,
                  borderRadius:7,
                  padding:"10px 12px"
                }}>
                  <div style={{...sm,fontSize:9,color:MUTED}}>
                    LATEST SENTINEL-2 IMAGE
                  </div>

                  <div style={{
                    ...ss,
                    fontSize:14,
                    color:CYAN,
                    marginTop:5,
                    fontWeight:600
                  }}>
                    {dashData.latest_satellite_date||"Waiting for imagery"}
                  </div>
                </div>

                <div style={{
                  background:BG,
                  border:`1px solid ${BORDER}`,
                  borderRadius:7,
                  padding:"10px 12px"
                }}>
                  <div style={{...sm,fontSize:9,color:MUTED}}>
                    AUTOMATIC ALERTS
                  </div>

                  <div style={{
                    ...ss,
                    fontSize:14,
                    color:AMBER,
                    marginTop:5,
                    fontWeight:600
                  }}>
                    {dashData.automatic_alerts||0}
                  </div>
                </div>

                <div style={{
                  background:BG,
                  border:`1px solid ${BORDER}`,
                  borderRadius:7,
                  padding:"10px 12px"
                }}>
                  <div style={{...sm,fontSize:9,color:MUTED}}>
                    SCAN MODE
                  </div>

                  <div style={{
                    ...ss,
                    fontSize:13,
                    color:GREEN,
                    marginTop:5,
                    fontWeight:600
                  }}>
                    20 cells / 10 min
                  </div>
                </div>

                <div style={{
                  background:BG,
                  border:`1px solid ${BORDER}`,
                  borderRadius:7,
                  padding:"10px 12px"
                }}>
                  <div style={{...sm,fontSize:9,color:MUTED}}>
                    COUNTRY COVERAGE
                  </div>

                  <div style={{
                    ...ss,
                    fontSize:13,
                    color:TEXT,
                    marginTop:5,
                    fontWeight:600
                  }}>
                    Ghana Grid ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 501 Cells
                  </div>
                </div>

              </div>

              <div style={{
                ...sm,
                fontSize:9,
                color:MUTED,
                marginTop:12,
                lineHeight:1.6
              }}>
                MINING indicates a surface-disturbance classification by the model consensus.
                NEW_MINING is generated only after a newer Sentinel-2 acquisition changes a cell
                from NOT_MINING to MINING.
              </div>

            </div>
            {/* AUTOMATIC DETECTION RESULTS */}
            <div className="qgif-card" style={{
              marginBottom:18,
              borderColor:"rgba(0,160,220,.28)"
            }}>

              <div style={{
                display:"flex",
                justifyContent:"space-between",
                alignItems:"center",
                gap:10,
                flexWrap:"wrap",
                marginBottom:12
              }}>

                <div>
                  <div style={{
                    ...ss,
                    fontSize:15,
                    fontWeight:700,
                    color:TEXT
                  }}>
                    Automatic Detection Results
                  </div>

                  <div style={{
                    ...sm,
                    fontSize:9,
                    color:MUTED,
                    marginTop:4
                  }}>
                    INDIVIDUAL MODEL VOTES + CONSENSUS
                  </div>
                </div>

                <div style={{
                  ...sm,
                  fontSize:10,
                  color:CYAN
                }}>
                  {ghanaMonitorCells.length} locations analysed
                </div>
              </div>

              {ghanaMonitorCells.length===0&&(
                <div style={{
                  ...ss,
                  fontSize:12,
                  color:MUTED,
                  padding:"15px 0"
                }}>
                  Waiting for automatic monitoring results...
                </div>
              )}

              <div style={{
                display:"grid",
                gap:10
              }}>

                {[...ghanaMonitorCells]
                  .sort((a,b)=>{
                    if(a.transition==="NEW_MINING")return -1;
                    if(b.transition==="NEW_MINING")return 1;

                    if(a.prediction==="MINING"&&b.prediction!=="MINING")return -1;
                    if(b.prediction==="MINING"&&a.prediction!=="MINING")return 1;

                    return Number(b.mining_vote_pct||0)-Number(a.mining_vote_pct||0);
                  })
                  .slice(0,30)
                  .map((cell,index)=>{

                    const isMining=
                      cell.prediction==="MINING";

                    const isNew=
                      cell.transition==="NEW_MINING";

                    const isRecovering=
                      cell.transition==="RECOVERING_OR_INACTIVE";

                    const models=
                      Object.entries(
                        cell?.research_models?.models||{}
                      );

                    const miningModels=
                      models.filter(
                        ([,m])=>
                          String(
                            m?.prediction||
                            m?.label||
                            ""
                          ).toUpperCase()==="MINING"
                      ).length;

                    return(
                      <div
                        key={cell.id||index}
                        style={{
                          background:BG,
                          border:`1px solid ${
                            isNew
                              ?AMBER+"88"
                              :isMining
                                ?RED+"66"
                                :isRecovering
                                  ?CYAN+"66"
                                  :BORDER
                          }`,
                          borderRadius:9,
                          padding:"12px 14px"
                        }}
                      >

                        <div style={{
                          display:"flex",
                          justifyContent:"space-between",
                          alignItems:"flex-start",
                          gap:12,
                          flexWrap:"wrap"
                        }}>

                          <div style={{minWidth:220}}>

                            <div style={{
                              ...ss,
                              fontSize:14,
                              color:TEXT,
                              fontWeight:700
                            }}>
                              {getAutomaticMonitorPlace(cell)}
                            </div>

                            <div style={{
                              ...sm,
                              fontSize:9,
                              color:MUTED,
                              marginTop:4
                            }}>
                              {Number(cell.lat).toFixed(4)}, {Number(cell.lng).toFixed(4)}
                              {"  Ãƒâ€šÃ‚Â·  "}
                              Sentinel-2 {cell.satellite_date||"unknown"}
                            </div>

                          </div>

                          <div style={{
                            display:"flex",
                            gap:7,
                            flexWrap:"wrap",
                            alignItems:"center"
                          }}>

                            <Tag
                              label={
                                isNew
                                  ?"NEW MINING"
                                  :isRecovering
                                    ?"RECOVERING"
                                    :cell.prediction
                              }
                              color={
                                isNew
                                  ?AMBER
                                  :isMining
                                    ?RED
                                    :isRecovering
                                      ?CYAN
                                      :GREEN
                              }
                            />

                            <div style={{
                              ...sm,
                              fontSize:11,
                              color:isMining?RED:GREEN,
                              fontWeight:700
                            }}>
                              {Number(cell.mining_vote_pct||0)}% MINING VOTE
                            </div>

                          </div>
                        </div>

                        <div style={{
                          marginTop:10,
                          paddingTop:10,
                          borderTop:`1px solid ${BORDER2}`
                        }}>

                          <div style={{
                            ...sm,
                            fontSize:9,
                            color:MUTED,
                            marginBottom:7,
                            letterSpacing:".06em"
                          }}>
                            MODEL CONSENSUS
                            {models.length>0
                              ?` Ãƒâ€šÃ‚Â· ${miningModels} OF ${models.length} AVAILABLE MODELS VOTED MINING`
                              :""
                            }
                          </div>

                          {models.length===0?(
                            <div style={{
                              ...ss,
                              fontSize:11,
                              color:MUTED
                            }}>
                              Detailed model outputs were not stored for this older observation.
                            </div>
                          ):(
                            <div style={{
                              display:"grid",
                              gridTemplateColumns:
                                "repeat(auto-fit,minmax(145px,1fr))",
                              gap:6
                            }}>

                              {models.map(([modelName,result])=>{

                                const prediction=
                                  String(
                                    result?.prediction||
                                    result?.label||
                                    "UNKNOWN"
                                  ).toUpperCase();

                                const pct =
                                  result?.mining_probability_pct ??
                                  result?.mining_probability ??
                                  result?.probability_pct ??
                                  null;

                                const decisionScore =
                                  result?.decision_score ?? null;

                                const unavailable =
                                  result?.status === "NOT_AVAILABLE";

                                return(
                                  <div
                                    key={modelName}
                                    style={{
                                      background:P2,
                                      border:`1px solid ${BORDER}`,
                                      borderRadius:6,
                                      padding:"8px 9px"
                                    }}
                                  >

                                    <div style={{
                                      ...sm,
                                      fontSize:9,
                                      color:MUTED,
                                      textTransform:"uppercase"
                                    }}>
                                      {modelName.replaceAll("_"," ")}
                                    </div>

                                    <div style={{
                                      display:"flex",
                                      justifyContent:"space-between",
                                      alignItems:"center",
                                      gap:5,
                                      marginTop:5
                                    }}>

                                      <span style={{
                                        ...ss,
                                        fontSize:10,
                                        fontWeight:700,
                                        color:
                                          unavailable
                                            ?MUTED
                                            :prediction==="MINING"
                                              ?RED
                                              :prediction==="NOT_MINING"
                                                ?GREEN
                                                :AMBER
                                      }}>
                                        {
                                          unavailable
                                            ?"NOT AVAILABLE"
                                            :prediction
                                        }
                                      </span>

                                      {!unavailable && pct!==null && pct!==undefined && (
                                        <span style={{
                                          ...sm,
                                          fontSize:10,
                                          color:CYAN
                                        }}>
                                          {
                                            Number(pct)<=1
                                              ?`${(Number(pct)*100).toFixed(2)}%`
                                              :`${Number(pct).toFixed(2)}%`
                                          }
                                        </span>
                                      )}

                                      {!unavailable && pct==null && decisionScore!=null && (
                                        <span style={{
                                          ...sm,
                                          fontSize:10,
                                          color:CYAN
                                        }}>
                                          Score {Number(decisionScore).toFixed(4)}
                                        </span>
                                      )}

                                    </div>

                                    {unavailable && result?.message && (
                                      <div style={{
                                        ...ss,
                                        fontSize:9,
                                        color:MUTED,
                                        marginTop:5,
                                        lineHeight:1.4
                                      }}>
                                        {result.message}
                                      </div>
                                    )}

                                  </div>
                                );
                              })}

                            </div>
                          )}

                        </div>

                      </div>
                    );
                  })}

              </div>

              {ghanaMonitorCells.length>30&&(
                <div style={{
                  ...sm,
                  fontSize:9,
                  color:MUTED,
                  textAlign:"center",
                  marginTop:10
                }}>
                  Showing 30 highest-priority locations from {ghanaMonitorCells.length} scanned cells.
                </div>
              )}

            </div>
            <div className="section-label">System Status</div>
            <div className="stat-grid" style={{marginBottom:16}}>
              {[["Status",dashData.system_status?.includes("ACTIVE")?"Active":"Offline",dashData.system_status?.includes("ACTIVE")?GREEN:RED],["Last Check",dashData.last_full_check||"Never",CYAN],["Total Runs",dashData.total_monitoring_runs||0,PURPLE],["Alerts",dashData.total_alerts_ever||0,AMBER],["Critical",dashData.active_critical_alerts||0,RED],["Warnings",dashData.active_warning_alerts||0,AMBER]].map(([l,v,c])=>(
                <div key={l} className="stat-box">
                  <div className="stat-label">{l}</div>
                  <div className="stat-value" style={{color:c,fontSize:typeof v==="string"&&v.length>6?12:18}}>{v}</div>
                </div>
              ))}
            </div>

            <div className="section-label">Region Status</div>
            <div style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(175px,1fr))",gap:6,marginBottom:16}}>
              {(dashData.regions||[]).map(r=>(
                <div key={r.region} className="qgif-card" style={{padding:"10px 12px",borderColor:r.latest_threat_level==="CRITICAL"?"rgba(204,34,34,.4)":r.latest_threat_level==="HIGH"?"rgba(204,102,0,.3)":undefined}}>
                  <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:6}}>
                    <div style={{...ss,fontSize:11,fontWeight:600,color:TEXT}}>{(r.region||"").replace(" Region","")}</div>
                    {r.latest_threat_level&&<Tag label={r.latest_threat_level} color={SEV_C[r.latest_threat_level]||MUTED}/>}
                  </div>
                  {r.latest_gap!=null?(<div style={{display:"flex",gap:12}}>
                    <div><div style={{...sm,fontSize:8,color:MUTED}}>GAP</div><div style={{...ss,fontSize:14,fontWeight:700,color:r.latest_gap>0.3?RED:r.latest_gap>0.15?AMBER:GREEN}}>{r.latest_gap}</div></div>
                    <div><div style={{...sm,fontSize:8,color:MUTED}}>MINING</div><div style={{...ss,fontSize:14,fontWeight:700,color:r.latest_mining_score>60?RED:r.latest_mining_score>30?AMBER:GREEN}}>{r.latest_mining_score}</div></div>
                    <div><div style={{...sm,fontSize:8,color:MUTED}}>DATE</div><div style={{...ss,fontSize:10,color:MUTED}}>{r.last_checked||"ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â"}</div></div>
                  </div>):<div style={{...ss,fontSize:11,color:MUTED}}>No data yet</div>}
                </div>
              ))}
            </div>

            {((dashData.recent_critical_alerts||[]).length+(dashData.recent_warnings||[]).length)>0&&(
              <div style={{marginBottom:16}}>
                <div className="section-label">Recent Alerts</div>
                {[...(dashData.recent_critical_alerts||[]),...(dashData.recent_warnings||[])].map((alert,i)=>(
                  <div key={i} className={"qgif-card "+(SC[alert.severity]||"")} style={{padding:"10px 14px",marginBottom:6}}>
                    <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:6}}>
                      <Tag label={alert.severity} color={SEV_COL[alert.severity]||CYAN}/>
                      <span style={{...sm,fontSize:9,color:MUTED}}>{alert.date}</span>
                    </div>
                    <div style={{...ss,fontSize:12,color:TEXT,lineHeight:1.6,marginBottom:4}}>{alert.message}</div>
                    <div style={{...ss,fontSize:11,color:CYAN,fontWeight:600}}>Action: {alert.recommended_action}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {monitorLoading&&<Spinner label="Running satellite checks for all 12 regions ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â please wait 3 to 5 minutes"/>}
        {!monitorLoading&&monitorData&&!monitorData._error&&(
          <div className="qgif-card" style={{marginBottom:16,borderColor:"rgba(0,135,90,.3)"}}>
            <div className="section-label" style={{color:GREEN}}>Check Complete ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â {monitorData.checked_at?.split('T')[0]}</div>
            <div className="stat-grid">
              {[["Checked",monitorData.regions_checked,CYAN],["OK",monitorData.regions_ok,GREEN],["Alerts",monitorData.new_alerts,monitorData.new_alerts>0?AMBER:GREEN],["Critical",monitorData.critical_alerts,monitorData.critical_alerts>0?RED:GREEN]].map(([l,v,c])=>(
                <div key={l} className="stat-box"><div className="stat-label">{l}</div><div className="stat-value" style={{color:c}}>{v}</div></div>
              ))}
            </div>
            {monitorData.alerts?.length>0?(<div style={{marginTop:12}}>
              <div className="section-label">New Alerts</div>
              {monitorData.alerts.map((alert,i)=>(
                <div key={i} className={"qgif-card "+(SC[alert.severity]||"")} style={{padding:"10px 12px",marginBottom:6}}>
                  <Tag label={alert.severity} color={SEV_COL[alert.severity]||CYAN}/>
                  <div style={{...ss,fontSize:12,color:TEXT,marginTop:6,lineHeight:1.6}}>{alert.message}</div>
                  <div style={{...ss,fontSize:11,color:CYAN,marginTop:4,fontWeight:600}}>Action: {alert.recommended_action}</div>
                </div>
              ))}
            </div>):<div style={{...ss,fontSize:12,color:GREEN,marginTop:8}}>No significant changes detected since the last check.</div>}
          </div>
        )}

        <div className="qgif-card" style={{borderColor:"rgba(91,33,182,.3)"}}>
          <div className="section-label">Register for Monitoring Alerts</div>
          <div style={{...ss,fontSize:12,color:TEXT2,marginBottom:12,lineHeight:1.7}}>Receive automatic email alerts when TerraGuard AI detects new environmental disturbances. Alerts are sent within hours of each monthly satellite check.</div>
          <div style={{display:"flex",flexDirection:"column",gap:8,marginBottom:10}}>
            <input className="qgif-input" value={email} onChange={e=>setEmail(e.target.value)} placeholder="Email address"/>
            <input className="qgif-input" value={orgName} onChange={e=>setOrgName(e.target.value)} placeholder="Organisation name (optional)"/>
            <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
              <button className="qgif-btn-primary" onClick={registerAlert} disabled={regLoading||!email} style={{flex:1}}>{regLoading?"Registering...":"Register for Alerts"}</button>
              <button className="qgif-btn-secondary" onClick={sendTestEmail} disabled={testEmailLoading||!email} style={{flex:1}}>{testEmailLoading?"Sending...":"Send Test Email"}</button>
            </div>
          </div>
          {regStatus&&!regStatus.error&&<div style={{...ss,fontSize:12,color:GREEN,marginBottom:4}}>Registration confirmed ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â {regStatus.message}</div>}
          {regStatus?.error&&<div style={{...ss,fontSize:12,color:AMBER,marginBottom:4}}>Error: {regStatus.error}</div>}
          {testEmailStatus&&<div style={{...ss,fontSize:12,color:testEmailStatus.status==="SENT"?GREEN:AMBER,marginBottom:4}}>{testEmailStatus.status==="SENT"?"Test email sent successfully ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â check your inbox.":"Error: "+testEmailStatus.message}</div>}
          <div style={{...sm,fontSize:9,color:MUTED,marginTop:8,lineHeight:1.7}}>Alert levels: Watch (minor increase) Ãƒâ€šÃ‚Â· Warning (significant increase, field visit recommended) Ãƒâ€šÃ‚Â· Critical (major disturbance, immediate action required)</div>
        </div>

        <div style={{height:80}}/>
      </div>
    </div>
  );
}


function LiveResearchModelPanel({liveDetect}){
  const research = liveDetect?.final_research_models;
  const models = research?.models || {};
  const consensus = research?.consensus;

  if(!research) return null;

  const rows = Object.values(models);

  const prettyName = (m) =>
    m?.model ||
    "Research Model";

  const probability = (m) => {
    if(typeof m?.mining_probability_pct === "number"){
      return m.mining_probability_pct.toFixed(2) + "%";
    }
    if(typeof m?.score === "number" && m?.score_type === "probability"){
      return (m.score * 100).toFixed(2) + "%";
    }
    return null;
  };

  const statusColor = (prediction) =>
    prediction === "MINING"
      ? "#ef4444"
      : prediction === "NOT_MINING"
        ? "#10b981"
        : "#94a3b8";

  return (
    <div style={{
      marginTop:10,
      padding:10,
      border:"1px solid rgba(148,163,184,.22)",
      borderRadius:8,
      background:"rgba(15,23,42,.55)"
    }}>

      <div style={{
        fontSize:11,
        fontWeight:700,
        marginBottom:8,
        letterSpacing:".05em"
      }}>
        LIVE MODEL CONSENSUS
      </div>

      {consensus && (
        <div style={{
          padding:"9px 10px",
          marginBottom:9,
          borderRadius:7,
          border:`1px solid ${statusColor(consensus.prediction)}55`
        }}>
          <div style={{fontSize:12,fontWeight:700}}>
            Consensus: {consensus.prediction}
          </div>

          <div style={{fontSize:11,opacity:.85,marginTop:3}}>
            {consensus.mining_vote_pct}% of {consensus.models_available} available models voted MINING
          </div>
        </div>
      )}

      <div style={{
        display:"grid",
        gridTemplateColumns:"1fr",
        gap:6
      }}>
        {rows.map((m,i)=>{

          if(m?.status === "NOT_AVAILABLE"){
            return (
              <div key={i} style={{
                padding:"8px 9px",
                border:"1px solid rgba(148,163,184,.18)",
                borderRadius:6
              }}>
                <div style={{fontSize:11,fontWeight:600}}>
                  {prettyName(m)}
                </div>
                <div style={{fontSize:10,opacity:.65,marginTop:2}}>
                  NOT AVAILABLE ? {m.message || "Required input unavailable"}
                </div>
              </div>
            );
          }

          const pct = probability(m);

          return (
            <div key={i} style={{
              display:"flex",
              justifyContent:"space-between",
              alignItems:"center",
              gap:8,
              padding:"8px 9px",
              border:"1px solid rgba(148,163,184,.18)",
              borderRadius:6
            }}>
              <div>
                <div style={{fontSize:11,fontWeight:600}}>
                  {prettyName(m)}
                </div>

                {m?.score_type === "svm_decision_function" && (
                  <div style={{fontSize:9,opacity:.6}}>
                    Decision score: {Number(m.decision_score).toFixed(3)}
                  </div>
                )}
              </div>

              <div style={{textAlign:"right"}}>
                <div style={{
                  fontSize:11,
                  fontWeight:700,
                  color:statusColor(m?.prediction)
                }}>
                  {m?.prediction || "N/A"}
                </div>

                {pct && (
                  <div style={{fontSize:10,opacity:.75}}>
                    {pct} mining
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {research?.research_execution && (
        <div style={{
          fontSize:9,
          opacity:.55,
          marginTop:8,
          lineHeight:1.5
        }}>
          Quantum execution: {research.research_execution.quantum_simulation}.
          No physical quantum hardware or quantum speedup claimed.
        </div>
      )}

    </div>
  );
}


function App(){
  const [role,setRole]=useState(ROLES[0]);
  const [layer,setLayer]=useState(LAYERS[0]);
  const [region,setRegion]=useState(null);
  const [prediction,setPrediction]=useState(null);
  const [loading,setLoading]=useState(false);
  const [customQ,setCustomQ]=useState("");
  const [showRoleModal,setShowRoleModal]=useState(false);
  const [time,setTime]=useState("");
  const [activeRegion,setActiveRegion]=useState(null);
  const [activeTab,setActiveTab]=useState("Map");
  // New map state
  const [searchQuery,setSearchQuery]=useState("");
  const [mapCenter,setMapCenter]=useState(null);
  const [showHotspots,setShowHotspots]=useState(true);
  const [showTowns,setShowTowns]=useState(true);
  const [showRivers,setShowRivers]=useState(false); // eslint-disable-line no-unused-vars
  const [clickedCoord,setClickedCoord]=useState(null);
  const [qData,setQData]=useState(null);
  const [qLoading,setQLoading]=useState(false);
  const [qType,setQType]=useState("land");
  const [riskData,setRiskData]=useState(null);
  const [riskLoading,setRiskLoading]=useState(false);
  const [scData,setScData]=useState(null);
  const [scLoading,setScLoading]=useState(false);
  const [scScenario,setScScenario]=useState("mining_doubles");
  const [scIntensity,setScIntensity]=useState(75);
  const [scRegion,setScRegion]=useState("Western Region");
  const [diseaseData,setDiseaseData]=useState(null);
  const [diseaseLoading,setDiseaseLoading]=useState(false);
  const [lawyerData,setLawyerData]=useState(null);
  const [lawyerLoading,setLawyerLoading]=useState(false);
  const [damData,setDamData]=useState(null);
  const [damLoading,setDamLoading]=useState(false);
  const [insuranceData,setInsuranceData]=useState(null);
  const [insuranceLoading,setInsuranceLoading]=useState(false);
  const [airData,setAirData]=useState(null);
  const [airLoading,setAirLoading]=useState(false);
  const [criminalData,setCriminalData]=useState(null);
  const [criminalLoading,setCriminalLoading]=useState(false);
  const [monitorData,setMonitorData]=useState(null);
  const [monitorLoading,setMonitorLoading]=useState(false);
  const [dashData,setDashData]=useState(null);
  const [dashLoading,setDashLoading]=useState(false);
  const [timelineData,setTimelineData]=useState(null);
  const [timelineLoading,setTimelineLoading]=useState(false);
  const [satData,setSatData]=useState(null);
  const [satLoading,setSatLoading]=useState(false);
  const [liveDetect,setLiveDetect]=useState(null);
  const [liveDetectLoading,setLiveDetectLoading]=useState(false);
  const [newMiningDetections,setNewMiningDetections]=useState([]);

  // Ghana-wide autonomous Sentinel-2 monitoring
  const [ghanaMonitorCells,setGhanaMonitorCells]=useState([]);
  const [ghanaMonitorSummary,setGhanaMonitorSummary]=useState(null);
  const [ghanaMonitorAlerts,setGhanaMonitorAlerts]=useState([]);

  const TABS=["Map","Classical ML","Quantum ML","Mining Alerts","Decision Support","Monitoring"];

  useEffect(()=>{const t=setInterval(()=>setTime(new Date().toLocaleTimeString("en-GB")+" GMT"),1000);return()=>clearInterval(t);},[]);

  const post=useCallback(async(url,body)=>{
    const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";
    const r=await fetch(BACKEND+url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    return r.json();
  },[]);

  // ----------------------------------------------------------
  // GHANA-WIDE AUTOMATIC MONITOR FEED
  // ----------------------------------------------------------
  const loadGhanaAutomaticMonitor=useCallback(async()=>{
    try{
      const BACKEND =
        window.location.hostname==="localhost"
          ?"http://localhost:5000"
          :"https://qgif-backen.onrender.com";

      const [stateResponse,alertResponse] =
        await Promise.all([
          fetch(BACKEND+"/monitoring/ghana-state"),
          fetch(BACKEND+"/monitoring/ghana-alerts")
        ]);

      const stateData=await stateResponse.json();
      const alertData=await alertResponse.json();

      if(stateData?.ok){
        setGhanaMonitorCells(
          Array.isArray(stateData.cells)
            ?stateData.cells
            :[]
        );

        setGhanaMonitorSummary(stateData);
      }

      const alerts=
        Array.isArray(alertData?.alerts)
          ?alertData.alerts
          :[];

      setGhanaMonitorAlerts(alerts);

      // Only genuine temporal NEW_MINING events belong
      // in the Mining Alerts page.
      const genuineNewMining=
        alerts
          .filter(a=>a.transition==="NEW_MINING")
          .map(a=>({
            name:a.location||"New Mining Area",
            lat:Number(a.lat),
            lng:Number(a.lng),

            date:
              a.satellite_date ||
              a.checked_at?.slice(0,10) ||
              "",

            transition:a.transition,

            consensus:{
              prediction:a.prediction,
              mining_vote_pct:
                Number(a.mining_vote_pct||0)
            },

            mining_probability_pct:
              Number(a.mining_vote_pct||0),

            automatic_monitor:true
          }))
          .filter(
            a=>
              Number.isFinite(a.lat) &&
              Number.isFinite(a.lng)
          );

      setNewMiningDetections(genuineNewMining);

      // Feed existing Monitoring dashboard with
      // country-wide autonomous monitoring summary.
      setDashData(prev=>({
        ...(prev||{}),

        system_status:
          "ACTIVE - GHANA-WIDE AUTOMATIC MONITORING",

        ghana_wide_monitor:true,

        total_ghana_cells:
          stateData?.total_ghana_cells ?? 501,

        cells_scanned:
          stateData?.cells_scanned ?? 0,

        cells_remaining:
          stateData?.cells_remaining ?? 0,

        mining_cells:
          stateData?.mining_cells ?? 0,

        not_mining_cells:
          stateData?.not_mining_cells ?? 0,

        latest_satellite_date:
          stateData?.latest_satellite_date || null,

        automatic_alerts:
          alerts.length,

        new_mining_alerts:
          alerts.filter(
            a=>a.transition==="NEW_MINING"
          ).length,

        recovering_cells:
          alerts.filter(
            a=>a.transition==="RECOVERING_OR_INACTIVE"
          ).length
      }));

    }catch(error){
      console.error(
        "Ghana automatic monitor feed error:",
        error
      );
    }
  },[]);

  useEffect(()=>{
    loadGhanaAutomaticMonitor();

    // UI refresh only.
    // Satellite monitor itself continues on its
    // separate 10-minute backend schedule.
    const timer=setInterval(
      loadGhanaAutomaticMonitor,
      30000
    );

    return()=>clearInterval(timer);
  },[loadGhanaAutomaticMonitor]);
  const runPrediction=useCallback(async(reg,lay,rol,q=null)=>{
    setLoading(true);setPrediction(null);
    try{const d=await post("/predict",{region:reg,layer:lay.key,role:rol.key,question:q});setPrediction(d);}
    catch(e){setPrediction({_error:e.message});}
    finally{setLoading(false);}
  },[post]);

  const runQuantum=useCallback(async(reg,type)=>{setQLoading(true);setQData(null);try{const d=await post(type==="land"?"/quantum/land-optimizer":"/quantum/route-optimizer",{region:reg||"Western Region"});setQData(d);}catch(e){setQData({_error:e.message});}finally{setQLoading(false);}},[post]);
  const runRisk=useCallback(async(reg)=>{setRiskLoading(true);setRiskData(null);try{const d=await post("/quantum/risk-scorer",{region:reg||"Western Region"});setRiskData(d);}catch(e){setRiskData({_error:e.message});}finally{setRiskLoading(false);}},[post]);
  const runScenario=useCallback(async()=>{setScLoading(true);setScData(null);try{const d=await post("/scenario",{region:scRegion,scenario:scScenario,intensity:scIntensity});setScData(d);}catch(e){setScData({_error:e.message});}finally{setScLoading(false);}},[post,scRegion,scScenario,scIntensity]);
  const runDisease=useCallback(async(reg)=>{setDiseaseLoading(true);setDiseaseData(null);try{const d=await post("/disease-intelligence",{region:reg||"Western Region"});setDiseaseData(d);}catch(e){setDiseaseData({_error:e.message});}finally{setDiseaseLoading(false);}},[post]);
  const runLawyer=useCallback(async(form)=>{setLawyerLoading(true);setLawyerData(null);try{const d=await post("/digital-lawyer",form);setLawyerData(d);}catch(e){setLawyerData({_error:e.message});}finally{setLawyerLoading(false);}},[post]);
  const runDam=useCallback(async(form)=>{setDamLoading(true);setDamData(null);try{const d=await post("/pit-collapse-risk",form);setDamData(d);}catch(e){setDamData({_error:e.message});}finally{setDamLoading(false);}},[post]);
  const runInsurance=useCallback(async(form)=>{setInsuranceLoading(true);setInsuranceData(null);try{const d=await post("/crop-insurance",form);setInsuranceData(d);}catch(e){setInsuranceData({_error:e.message});}finally{setInsuranceLoading(false);}},[post]);
  const runAir=useCallback(async(reg)=>{setAirLoading(true);setAirData(null);try{const d=await post("/air-quality",{region:reg});setAirData(d);}catch(e){setAirData({_error:e.message});}finally{setAirLoading(false);}},[post]);
  const runCriminal=useCallback(async(reg)=>{setCriminalLoading(true);setCriminalData(null);try{const d=await post("/criminal-network",{region:reg});setCriminalData(d);}catch(e){setCriminalData({_error:e.message});}finally{setCriminalLoading(false);}},[post]);
  const runSatelliteCheck=useCallback(async(reg)=>{setSatLoading(true);setSatData(null);try{const d=await post("/satellite-check",{region:reg});setSatData(d);}catch(e){setSatData({_error:e.message});}finally{setSatLoading(false);}},[post]);
  const runMonitor=useCallback(async()=>{setMonitorLoading(true);setMonitorData(null);try{const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";const r=await fetch(BACKEND+"/monitoring/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({secret:"qgif-monitor-2026"})});const d=await r.json();setMonitorData(d);}catch(e){setMonitorData({_error:e.message});}finally{setMonitorLoading(false);}},[]);
  const loadDash=useCallback(async()=>{setDashLoading(true);try{const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";const r=await fetch(BACKEND+"/monitoring/dashboard");const d=await r.json();setDashData(d);}catch(e){setDashData({_error:e.message});}finally{setDashLoading(false);}},[]);
  const runTimeline=useCallback(async(lat,lng,name)=>{setTimelineLoading(true);setTimelineData(null);try{const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";const r=await fetch(BACKEND+"/historical-timeline",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({lat,lng,name})});const d=await r.json();setTimelineData(d);}catch(e){setTimelineData({_error:e.message});}finally{setTimelineLoading(false);}},[]);

  const handleRegionClick=useCallback((name)=>{
    setRegion(name);setActiveRegion(name);setClickedCoord(null);
    runPrediction(name,layer,role);
    // Trigger live detection using region coordinates
    const rd=REGION_COORDS[name];
    if(rd){
      const label=name;
      setClickedCoord(label);
      setLiveDetectLoading(true);setLiveDetect(null);setSatData(null);
      const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";
      fetch(BACKEND+"/detect-live",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({lat:rd.lat,lng:rd.lng,name:label,radius:5})})
        .then(r=>r.json())
        .then(d=>{
          console.log('TerraGuard AI detect-live response:',JSON.stringify(d.ml_prediction));
          localStorage.setItem("qgif_last_live_detect",JSON.stringify(d)); localStorage.setItem("qgif_last_live_detect",JSON.stringify(d)); setLiveDetect(d);

      // Save newly detected mining locations
      if(d?.final_research_models?.consensus?.prediction==="MINING"){
        const regionCoords =
          typeof name!=="undefined" && REGION_COORDS?.[name]
            ? REGION_COORDS[name]
            : null;

        const detectedLat =
          typeof lat!=="undefined"
            ? Number(lat)
            : Number(
                regionCoords?.lat ??
                d?.lat ??
                d?.latitude ??
                d?.coordinates?.lat
              );

        const detectedLng =
          typeof lng!=="undefined"
            ? Number(lng)
            : Number(
                regionCoords?.lng ??
                d?.lng ??
                d?.longitude ??
                d?.coordinates?.lng
              );

        const detectedName =
          typeof label!=="undefined"
            ? label
            : typeof name!=="undefined"
              ? name
              : d?.location || "Detected Mining Area";

        if(Number.isFinite(detectedLat) && Number.isFinite(detectedLng)){
          setNewMiningDetections(prev=>{
            const item={
              name:detectedName,
              lat:detectedLat,
              lng:detectedLng,
              date:
                d?.imagery?.current_image_date ||
                d?.satellite_date ||
                new Date().toISOString().slice(0,10),
              consensus:d.final_research_models.consensus,
              mining_probability_pct:
                d?.final_research_models?.models?.mlp?.mining_probability_pct ?? null,
              models:d.final_research_models.models
            };

            const filtered=prev.filter(x=>
              !(
                Math.abs(Number(x.lat)-detectedLat)<0.0001 &&
                Math.abs(Number(x.lng)-detectedLng)<0.0001
              )
            );

            return [item,...filtered].slice(0,50);
          });
        }
      }
          if(d.satellite_indices){setSatData({
earth_engine_status:'CONNECTED - REAL SATELLITE DATA',
            satellite_date:d.imagery?.current_image_date,
            ndvi_mean:d.satellite_indices.ndvi_mean,
            ndvi_p10:d.satellite_indices.ndvi_p10,
            degradation_gap:Math.round((d.satellite_indices.ndvi_mean-d.satellite_indices.ndvi_p10)*1000)/1000,
            water_fraction_pct:d.satellite_indices.water_coverage_pct,
degradation_signal:d.mining_detection.score>50?'YES - land degradation detected':'No strong contrast signal',
          });}
        })
        .catch(e=>setLiveDetect({_error:e.message}))
        .finally(()=>setLiveDetectLoading(false));
    }
  },[layer,role,runPrediction]);
  const handleCoordClick=useCallback(async(lat,lng,name)=>{
const label=name||`${lat.toFixed(4)} N, ${Math.abs(lng).toFixed(4)} W`;
    setClickedCoord(label);setActiveRegion(null);
    setLiveDetectLoading(true);setLiveDetect(null);setSatData(null);
    const BACKEND=window.location.hostname==="localhost"?"http://localhost:5000":"https://qgif-backen.onrender.com";
    try{
      const r=await fetch(BACKEND+"/detect-live",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({lat,lng,name:label,radius:5})});
      const d=await r.json();
      console.log('TerraGuard AI detect-live response:', JSON.stringify(d.ml_prediction));
      localStorage.setItem("qgif_last_live_detect",JSON.stringify(d)); localStorage.setItem("qgif_last_live_detect",JSON.stringify(d)); setLiveDetect(d);

      // TERRAGUARD AUTOMATIC PIT INSTABILITY SCREENING
      // A pit-risk assessment is triggered only when the live model consensus
      // identifies the clicked satellite location as MINING.
      if(d?.final_research_models?.consensus?.prediction==="MINING"){
        await runDam({
          pitName: label,
          lat: Number(lat),
          lng: Number(lng),
          radius: 1.5
        });
      }

      // Save newly detected mining locations
      if(d?.final_research_models?.consensus?.prediction==="MINING"){
        const regionCoords =
          typeof name!=="undefined" && REGION_COORDS?.[name]
            ? REGION_COORDS[name]
            : null;

        const detectedLat =
          typeof lat!=="undefined"
            ? Number(lat)
            : Number(
                regionCoords?.lat ??
                d?.lat ??
                d?.latitude ??
                d?.coordinates?.lat
              );

        const detectedLng =
          typeof lng!=="undefined"
            ? Number(lng)
            : Number(
                regionCoords?.lng ??
                d?.lng ??
                d?.longitude ??
                d?.coordinates?.lng
              );

        const detectedName =
          typeof label!=="undefined"
            ? label
            : typeof name!=="undefined"
              ? name
              : d?.location || "Detected Mining Area";

        if(Number.isFinite(detectedLat) && Number.isFinite(detectedLng)){
          setNewMiningDetections(prev=>{
            const item={
              name:detectedName,
              lat:detectedLat,
              lng:detectedLng,
              date:
                d?.imagery?.current_image_date ||
                d?.satellite_date ||
                new Date().toISOString().slice(0,10),
              consensus:d.final_research_models.consensus,
              mining_probability_pct:
                d?.final_research_models?.models?.mlp?.mining_probability_pct ?? null,
              models:d.final_research_models.models
            };

            const filtered=prev.filter(x=>
              !(
                Math.abs(Number(x.lat)-detectedLat)<0.0001 &&
                Math.abs(Number(x.lng)-detectedLng)<0.0001
              )
            );

            return [item,...filtered].slice(0,50);
          });
        }
      }
      // Also set satData from the detection result for the existing satellite panel
      if(d.satellite_indices){setSatData({
earth_engine_status:'CONNECTED - REAL SATELLITE DATA',
        satellite_date:d.imagery?.current_image_date,
        ndvi_mean:d.satellite_indices.ndvi_mean,
        ndvi_p10:d.satellite_indices.ndvi_p10,
        degradation_gap:Math.round((d.satellite_indices.ndvi_mean - d.satellite_indices.ndvi_p10)*1000)/1000,
        water_fraction_pct:d.satellite_indices.water_coverage_pct,
degradation_signal:d.mining_detection.score>50?'YES - land degradation detected':'No strong contrast signal',
      });}
    }catch(e){setLiveDetect({_error:e.message});}
    finally{setLiveDetectLoading(false);}
    // Also run prediction for nearest region
    const regionDists=Object.entries(REGION_COORDS).map(([rname,rd])=>({rname,dist:Math.sqrt(Math.pow(rd.lat-lat,2)+Math.pow(rd.lng-lng,2))}));
    const nearest=regionDists.sort((a,b)=>a.dist-b.dist)[0];
    if(nearest){setRegion(nearest.rname);runPrediction(nearest.rname,layer,role);}
  },[layer,role,runPrediction,runDam]);
  const handleTabChange=useCallback((tab)=>{setActiveTab(tab);if(tab==="Monitoring"&&!dashData&&!dashLoading){loadDash();}},[dashData,dashLoading,loadDash]);

  return(
    <div style={{display:"grid",gridTemplateRows:"64px 1fr",height:"100vh",background:BG,color:TEXT,fontFamily:FB,fontSize:13,overflow:"hidden"}}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
        *{box-sizing:border-box;margin:0;padding:0;}
        body,html{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;background:#040D1A;color:#E2EEF9;}
        button{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;transition:all .15s;cursor:pointer;}
        input,select,textarea{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;}
        ::-webkit-scrollbar{width:3px;} ::-webkit-scrollbar-track{background:#040D1A;} ::-webkit-scrollbar-thumb{background:rgba(14,165,233,.2);border-radius:2px;}
        input:focus,select:focus,textarea:focus{outline:none;border-color:#0EA5E9!important;}

        @keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
        @keyframes scan{0%{top:0;opacity:0}5%{opacity:1}95%{opacity:1}100%{top:100%;opacity:0}}
        @keyframes qspin{to{transform:translate(-50%,-50%) rotate(360deg)}}
        @keyframes hspulse{0%{r:5;opacity:.9}100%{r:22;opacity:0}}
        @keyframes pulse{0%,100%{transform:scale(1);opacity:.8}50%{transform:scale(1.4);opacity:.3}}
        @keyframes fadein{from{opacity:0;transform:translateY(3px)}to{opacity:1;transform:translateY(0)}}

        /* typography */
        .t-display{font-size:18px;font-weight:600;letter-spacing:-.02em;line-height:1.3;}
        .t-title{font-size:14px;font-weight:600;letter-spacing:-.01em;}
        .t-body{font-size:13px;line-height:1.65;}
        .t-label{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:9px;font-weight:500;letter-spacing:.1em;text-transform:uppercase;color:#3D5A73;}
        .t-data{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:13px;}
        .t-data-lg{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:20px;font-weight:500;}

        /* cards */
        .card{background:#071526;border:1px solid rgba(14,165,233,.1);border-radius:8px;padding:14px 16px;margin-bottom:10px;}
        .card-hi{background:#071526;border:1px solid rgba(14,165,233,.22);border-radius:8px;padding:14px 16px;margin-bottom:10px;}
        .card-critical{border-left:3px solid #EF4444!important;}
        .card-high{border-left:3px solid #F59E0B!important;}
        .card-medium{border-left:3px solid #EAB308!important;}
        .card-low{border-left:3px solid #10B981!important;}

/* legacy card class names - map to new */
        .qgif-card{background:#071526;border:1px solid rgba(14,165,233,.1);border-radius:8px;padding:14px 16px;margin-bottom:10px;}
        .qgif-card-highlight{background:#071526;border:1px solid rgba(14,165,233,.22);border-radius:8px;padding:14px 16px;margin-bottom:10px;}

        /* buttons */
        .btn,.qgif-btn-primary,.qgif-btn-secondary{display:inline-flex;align-items:center;gap:6px;padding:8px 16px;border-radius:6px;font-size:13px;font-weight:500;cursor:pointer;transition:all .15s;}
        .btn-primary,.qgif-btn-primary{background:#0EA5E9;color:#040D1A;font-weight:600;border:none;}
        .btn-primary:hover,.qgif-btn-primary:hover{background:#38BDF8;}
        .btn-primary:disabled,.qgif-btn-primary:disabled{background:#3D5A73;cursor:not-allowed;}
        .btn-outline,.qgif-btn-secondary{background:transparent;color:#0EA5E9;border:1px solid rgba(14,165,233,.3);}
        .btn-outline:hover,.qgif-btn-secondary:hover{background:rgba(14,165,233,.08);}

        /* inputs */
        .input,.qgif-input{background:#071526;border:1px solid rgba(14,165,233,.15);border-radius:6px;padding:8px 12px;color:#E2EEF9;font-size:13px;width:100%;}
        .input:focus,.qgif-input:focus{border-color:#0EA5E9;}
        .select,.qgif-select{background:#071526;border:1px solid rgba(14,165,233,.15);border-radius:6px;padding:8px 12px;color:#E2EEF9;font-size:13px;width:100%;}

        /* stats */
        .stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(90px,1fr));gap:8px;margin-bottom:14px;}
        .stat-box{background:#071526;border:1px solid rgba(14,165,233,.08);border-radius:6px;padding:10px 12px;text-align:center;}
        .stat-label{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:9px;color:#3D5A73;letter-spacing:.08em;text-transform:uppercase;margin-bottom:4px;}
        .stat-value{font-size:18px;font-weight:600;}

        /* section label */
        .section-label{font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:9px;color:#3D5A73;letter-spacing:.12em;text-transform:uppercase;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid rgba(14,165,233,.07);}

        /* alert colours */
        .alert-critical{border-left:3px solid #EF4444;background:rgba(239,68,68,.05);}
        .alert-warning{border-left:3px solid #F59E0B;background:rgba(245,158,11,.05);}
        .alert-watch{border-left:3px solid #EAB308;background:rgba(234,179,8,.05);}
        .alert-improvement{border-left:3px solid #10B981;background:rgba(16,185,129,.05);}

        /* tab content */
        .tab-content{width:100%;height:100%;overflow-y:auto;-webkit-overflow-scrolling:touch;}
        .tab-inner{padding:20px;max-width:880px;}
        .tab-scroll{display:flex;gap:2px;overflow-x:auto;overflow-y:hidden;-webkit-overflow-scrolling:touch;scrollbar-width:none;flex:1;padding:0 2px;}
        .tab-scroll::-webkit-scrollbar{display:none;}

        .research-chip{
          display:inline-flex;
          align-items:center;
          min-height:26px;
          padding:0 9px;
          border-radius:6px;
          border:1px solid rgba(90,169,230,.24);
          background:rgba(90,169,230,.055);
          color:#9FC8E8;
          font-family:'IBM Plex Mono','Consolas',monospace;
          font-size:9px;
          letter-spacing:.025em;
          white-space:nowrap;
        }

        .research-chip.ok{
          border-color:rgba(76,183,130,.26);
          background:rgba(76,183,130,.06);
          color:#8FD2B0;
        }

        .qgif-brand-sub{
          display:block;
        }

        @media(max-width:920px){
          .qgif-brand-sub{display:none!important;}
          .research-chip{display:none!important;}
        }


        /* =====================================================
           TerraGuard AI-RESPONSIVE-2026
Desktop - Laptop - Tablet - Mobile
        ===================================================== */

        html,
        body,
        #root{
          width:100%;
          max-width:100%;
          min-height:100%;
          overflow-x:hidden!important;
        }

        .qgif-topbar{
          width:100%!important;
          max-width:100vw!important;
          min-width:0!important;
          overflow:visible!important;
          position:relative!important;
          z-index:5000!important;
        }

        .main-grid{
          width:100%!important;
          max-width:100vw!important;
          min-width:0!important;
        }

        .qgif-center-workspace{
          min-width:0!important;
          width:100%!important;
          max-width:100%!important;
        }

        .desktop-sidebar,
        .desktop-right{
          min-width:0!important;
        }

        .tab-scroll{
          min-width:0!important;
        }


        /* ==========================================
           LARGE DESKTOP
        ========================================== */

        @media(min-width:1501px){

          .main-grid{
            grid-template-columns:
              210px minmax(0,1fr) 330px!important;
          }

        }


        /* ==========================================
           STANDARD LAPTOP
        ========================================== */

        @media(max-width:1500px) and (min-width:1201px){

          .main-grid{
            grid-template-columns:
              180px minmax(0,1fr) 300px!important;
          }

          .qgif-brand-sub{
            display:none!important;
          }

          .research-chip-metrics{
            display:none!important;
          }

        }


        /* ==========================================
           SMALL LAPTOP
        ========================================== */

        @media(max-width:1200px) and (min-width:901px){

          .desktop-sidebar{
            display:none!important;
          }

          .main-grid{
            grid-template-columns:
              minmax(0,1fr) 290px!important;
          }

          .qgif-brand-sub,
          .research-chip,
          .research-chip-metrics{
            display:none!important;
          }

          .qgif-topbar{
            padding-left:10px!important;
            padding-right:10px!important;
            gap:7px!important;
          }

          .tab-scroll button{
            padding:6px 8px!important;
            font-size:10.5px!important;
          }

        }


        /* ==========================================
           TABLET
        ========================================== */

        @media(max-width:900px) and (min-width:769px){

          .desktop-sidebar{
            display:none!important;
          }

          .main-grid{
            grid-template-columns:
              minmax(0,1fr) 270px!important;
          }

          .qgif-brand-sub,
          .research-chip,
          .research-chip-metrics{
            display:none!important;
          }

          .qgif-topbar{
            padding:0 8px!important;
            gap:5px!important;
          }

          .tab-scroll button{
            flex:0 0 auto!important;
            padding:5px 7px!important;
            font-size:10px!important;
          }

        }


        /* ==========================================
           MOBILE
        ========================================== */

        @media(max-width:768px){

          html,
          body,
          #root{
            width:100%!important;
            max-width:100vw!important;
            overflow-x:hidden!important;
          }

          .qgif-topbar{
            height:56px!important;
            min-height:56px!important;
            padding:0 7px!important;
            gap:5px!important;
          }

          .qgif-brand-sub,
          .research-chip,
          .research-chip-metrics,
          .hide-mobile{
            display:none!important;
          }

          .qgif-topbar > div:first-child{
            padding-right:5px!important;
            border-right:none!important;
          }

          .tab-scroll{
            flex:1 1 auto!important;
            min-width:0!important;
            overflow-x:auto!important;
            overflow-y:hidden!important;
            white-space:nowrap!important;
            scrollbar-width:none!important;
          }

          .tab-scroll::-webkit-scrollbar{
            display:none!important;
          }

          .tab-scroll button{
            flex:0 0 auto!important;
            padding:5px 8px!important;
            font-size:10px!important;
            border-radius:5px!important;
          }

          .main-grid{
            display:grid!important;
            grid-template-columns:
              minmax(0,1fr)!important;

            width:100%!important;
            max-width:100vw!important;

            height:calc(100vh - 56px)!important;
            min-height:0!important;
          }

          .desktop-sidebar,
          .desktop-right{
            display:none!important;
          }

          .qgif-center-workspace{
            width:100%!important;
            height:100%!important;
            max-width:100vw!important;
            overflow:hidden!important;
          }

          .leaflet-container{
            width:100%!important;
            height:100%!important;
          }

          .mobile-bottom{
            display:flex!important;

            position:fixed!important;

            left:0!important;
            right:0!important;
            bottom:0!important;

            width:100%!important;
            max-width:100vw!important;

            max-height:52vh!important;

            overflow-y:auto!important;
            overflow-x:hidden!important;

            z-index:2000!important;

            border-radius:
              14px 14px 0 0!important;

            box-shadow:
              0 -12px 35px rgba(0,0,0,.35)!important;
          }

          .mobile-fullscreen-tab{
            display:flex!important;

            position:fixed!important;

            top:56px!important;
            left:0!important;
            right:0!important;
            bottom:0!important;

            width:100%!important;
            max-width:100vw!important;

            background:#08111D!important;

            overflow-y:auto!important;
            overflow-x:hidden!important;

            -webkit-overflow-scrolling:
              touch!important;

            flex-direction:column!important;

            z-index:1800!important;
          }

          .tab-inner{
            width:100%!important;
            max-width:none!important;
            padding:14px!important;
          }

          .stat-grid{
            grid-template-columns:
              repeat(2,minmax(0,1fr))!important;
          }

          input,
          select,
          textarea{
            font-size:16px!important;
          }

        }


        /* ==========================================
           SMALL PHONES
        ========================================== */

        @media(max-width:480px){

          .qgif-topbar{
            padding:0 5px!important;
          }

          .qgif-topbar > div:first-child > div:first-child{
            width:28px!important;
            height:28px!important;
          }

          .tab-scroll button{
            padding:5px 7px!important;
            font-size:9.5px!important;
          }

          .mobile-bottom{
            max-height:56vh!important;
          }

          .tab-inner{
            padding:11px!important;
          }

        }


        @media(max-width:360px){

          .tab-scroll button{
            padding:4px 6px!important;
            font-size:9px!important;
          }

          .stat-grid{
            grid-template-columns:1fr!important;
          }

        }

        /* leaflet */
        .qgif-tooltip{background:#071526!important;border:1px solid rgba(14,165,233,.25)!important;color:#E2EEF9!important;font-family:'IBM Plex Sans','Segoe UI',sans-serif!important;font-size:12px!important;padding:8px 12px!important;border-radius:6px!important;}
        .leaflet-container{background:#040D1A!important;}
        .leaflet-control-attribution{background:rgba(7,21,38,.9)!important;color:#3D5A73!important;font-size:9px!important;}
        .leaflet-control-attribution a{color:#0EA5E9!important;}
        .leaflet-control-zoom a{background:#071526!important;color:#0EA5E9!important;border-color:rgba(14,165,233,.2)!important;}
        .leaflet-control-zoom a:hover{background:#0A1E33!important;}
        .leaflet-container{touch-action:pan-x pan-y!important;}
        .qgif-hotspot{background:#071526!important;border:1px solid rgba(239,68,68,.3)!important;color:#FCA5A5!important;}

        /* mobile */
        @media(max-width:768px){
          .desktop-sidebar,.desktop-right{display:none!important;}
          .mobile-bottom{display:flex!important;}
          .main-grid{grid-template-columns:1fr!important;}
          .hide-mobile{display:none!important;}
          .tab-inner{padding:12px;}
          .stat-grid{grid-template-columns:repeat(3,1fr)!important;}
        }
        @media(min-width:769px){.mobile-bottom{display:none!important;}}
        .mobile-bottom{display:none;position:fixed;bottom:0;left:0;right:0;background:#071526;border-top:1px solid rgba(14,165,233,.12);z-index:2000;flex-direction:column;max-height:65vh;overflow-y:auto;-webkit-overflow-scrolling:touch;}
        @media(max-width:768px){.mobile-fullscreen-tab{display:flex!important;position:fixed;top:64px;left:0;right:0;bottom:0;z-index:500;background:#040D1A;overflow-y:auto;-webkit-overflow-scrolling:touch;flex-direction:column;}}
        @media(min-width:769px){.mobile-fullscreen-tab{display:none!important;}}
      `}</style>

      {/* TOPBAR */}
      <div className="qgif-topbar" style={{
        display:"flex",
        alignItems:"center",
        padding:"0 18px",
        background:"rgba(13,24,38,.97)",
        borderBottom:`1px solid ${BORDER}`,
        height:64,
        gap:14,
        boxShadow:"0 8px 28px rgba(0,0,0,.12)"
      }}>

        {/* RESEARCH BRAND */}
        <div style={{
          display:"flex",
          alignItems:"center",
          gap:10,
          flexShrink:0,
          paddingRight:16,
          borderRight:`1px solid ${BORDER}`
        }}>

          <div style={{
            width:34,
            height:34,
            border:`1px solid ${CYAN}55`,
            borderRadius:8,
            display:"flex",
            alignItems:"center",
            justifyContent:"center",
            fontFamily:FM,
            fontSize:13,
            fontWeight:600,
            color:CYAN,
            background:`${CYAN}0C`
          }}>
            Q
          </div>

          <div>
            <div style={{
              fontFamily:FH,
              fontSize:15,
              fontWeight:700,
              color:TEXT,
              letterSpacing:"-.015em",
              lineHeight:1.15
            }}>
              TerraGuard AI
            </div>
<a
  href="https://www.researchgate.net/lab/QAnanse-Lab-Peter-Nimbe"
  target="_blank"
  rel="noopener noreferrer"
  title="Open QAnanse Research Lab"
  style={{
    marginLeft:10,
    padding:"4px 9px",
    borderRadius:6,
    border:"1px solid rgba(37,99,235,.45)",
    background:"rgba(37,99,235,.10)",
    color:CYAN,
    fontSize:10,
    fontWeight:700,
    letterSpacing:".04em",
    textDecoration:"none",
    whiteSpace:"nowrap"
  }}
>
  Powered by QAnanse Lab
</a>

            <div className="qgif-brand-sub" style={{
              fontFamily:FB,
              fontSize:9.5,
              color:MUTED,
              marginTop:3,
              whiteSpace:"nowrap"
            }}>
              TerraGuard AI
            </div>
          </div>
        </div>


        {/* NAVIGATION */}
        <div style={{
          display:"flex",
          alignItems:"center",
          gap:4,
          flex:1,
          justifyContent:"center",
          minWidth:0
        }}>

          {TABS.map(tab=>(
            <button
              key={tab}
              onClick={()=>setActiveTab(tab)}
              style={{
                padding:"8px 13px",
                borderRadius:7,
                border:`1px solid ${activeTab===tab?CYAN:"transparent"}`,
                background:activeTab===tab?`${CYAN}10`:"transparent",
                color:activeTab===tab?CYAN:MUTED,
                cursor:"pointer",
                fontFamily:FB,
                fontSize:12,
                fontWeight:600,
                whiteSpace:"nowrap"
              }}
            >
              {tab}
            </button>
          ))}

          <details
            style={{
              position:"relative"
            }}
          >
            <summary
              style={{
                listStyle:"none",
                padding:"8px 13px",
                borderRadius:7,
                border:`1px solid ${
                  ["Evidence","Training & Annotation"].includes(activeTab)
                    ? CYAN
                    : "transparent"
                }`,
                background:
                  ["Evidence","Training & Annotation"].includes(activeTab)
                    ? `${CYAN}10`
                    : "transparent",
                color:
                  ["Evidence","Training & Annotation"].includes(activeTab)
                    ? CYAN
                    : MUTED,
                cursor:"pointer",
                fontFamily:FB,
                fontSize:12,
                fontWeight:600,
                whiteSpace:"nowrap"
              }}
            >
              More ?
            </summary>

            <div
              style={{
                position:"absolute",
                top:"calc(100% + 9px)",
                right:0,
                width:230,
                padding:7,
                background:"rgba(8,20,35,.99)",
                border:`1px solid ${BORDER}`,
                borderRadius:10,
                boxShadow:"0 18px 45px rgba(0,0,0,.45)",
                zIndex:99999
              }}
            >

              {[
                ["Evidence","Evidence"],
                ["Training & Annotation","Training & Annotation"]
              ].map(([label,target])=>(
                <button
                  key={label}
                  onClick={(e)=>{
                    setActiveTab(target);
                    e.currentTarget
                      .closest("details")
                      ?.removeAttribute("open");
                  }}
                  style={{
                    display:"block",
                    width:"100%",
                    textAlign:"left",
                    padding:"11px 12px",
                    margin:0,
                    border:"none",
                    borderRadius:7,
                    background:
                      activeTab===target
                        ? `${CYAN}12`
                        : "transparent",
                    color:
                      activeTab===target
                        ? CYAN
                        : TEXT,
                    cursor:"pointer",
                    fontFamily:FB,
                    fontSize:12
                  }}
                >
                  {label}
                </button>
              ))}

              <div
                style={{
                  borderTop:`1px solid ${BORDER}`,
                  margin:"6px 5px",
                  paddingTop:8
                }}
              >
                <div
                  style={{
                    fontFamily:FM,
                    fontSize:9,
                    color:MUTED,
                    padding:"4px 7px"
                  }}
                >
                  TERRAGUARD AI RESOURCES
                </div>

                <div
                  style={{
                    fontFamily:FB,
                    fontSize:11,
                    color:MUTED,
                    padding:"5px 7px"
                  }}
                >
                  Help & Resources
                </div>
              </div>

            </div>
          </details>

        </div>


        {/* RESEARCH STATUS */}
        <div style={{
          display:"flex",
          alignItems:"center",
          gap:7,
          flexShrink:0,
          marginLeft:"auto"
        }}>

          <span className="research-chip ok">
Stage-B - validated
          </span>

          <span className="research-chip research-chip-metrics">
37 observations - 9 sites
          </span>

          <button
            onClick={()=>setShowRoleModal(true)}
            style={{
              padding:"6px 9px",
              borderRadius:6,
              border:`1px solid ${BORDER}`,
              background:"transparent",
              color:TEXT2,
              fontFamily:FB,
              fontSize:10.5,
              fontWeight:500,
              whiteSpace:"nowrap"
            }}
          >
            {role.icon}
            <span className="hide-mobile" style={{marginLeft:5}}>
              {role.label}
            </span>
          </button>

          <span className="hide-mobile" style={{
            fontFamily:FM,
            fontSize:9,
            color:MUTED,
            whiteSpace:"nowrap"
          }}>
            {time}
          </span>
        </div>
      </div>
      <div className="main-grid" style={{display:"grid",gridTemplateColumns:"190px minmax(0,1fr) 310px",height:"calc(100vh - 64px)",width:"100%",minWidth:0,overflow:"hidden"}}>
        <div className="desktop-sidebar" style={{background:PANEL,borderRight:`1px solid ${BORDER}`,overflowY:"auto"}}>
          <div style={{padding:"10px 8px",borderBottom:`1px solid ${BORDER2}`}}>
            <Label text="ANALYSIS LAYERS"/>
            {LAYERS.map(l=>(
              <button key={l.key} onClick={()=>{setLayer(l);if(region)runPrediction(region,l,role);}} style={{display:"flex",alignItems:"center",gap:7,padding:"6px 8px",borderRadius:5,width:"100%",textAlign:"left",border:`1px solid ${layer.key===l.key?CYAN:BORDER2}`,marginBottom:2,cursor:"pointer",fontSize:11,fontFamily:FB,background:layer.key===l.key?`${CYAN}10`:"transparent",color:layer.key===l.key?CYAN:TEXT2}}>
                <span>{l.icon}</span><span>{l.label}</span>
              </button>
            ))}
          </div>
          <div style={{padding:"10px 8px"}}>
            <Label text="RISK BY REGION"/>
            {/* Quick region selector dropdown */}
            <div style={{marginBottom:8}}>
              <select
                onChange={e=>{if(e.target.value)handleRegionClick(e.target.value);}}
                style={{width:"100%",padding:"7px 8px",background:BG,border:`1px solid ${CYAN}`,borderRadius:6,color:CYAN,fontSize:11,fontFamily:FB,cursor:"pointer",outline:"none"}}>
<option value="">Quick Select Region...</option>
                {REGIONS.map(r=>(
<option key={r.name} value={r.name}>{r.name} - {r.risk}</option>
                ))}
              </select>
            </div>
            {REGIONS.map(r=>(
              <div key={r.name} onClick={()=>handleRegionClick(r.name)} style={{display:"flex",alignItems:"center",justifyContent:"space-between",padding:"5px 0",borderBottom:`1px solid ${BORDER2}`,cursor:"pointer"}}>
                <span style={{fontFamily:FB,fontSize:11,color:activeRegion===r.name?CYAN:TEXT}}>{r.name}</span>
                <Tag label={r.risk} color={SEV_C[r.risk]||MUTED}/>
              </div>
            ))}
          </div>
        </div>

        <div className="qgif-center-workspace" style={{overflow:"hidden",position:"relative",minWidth:0}}>
          <div style={{display:activeTab==="Map"?"block":"none",width:"100%",height:"100%"}}><MapTab layer={layer} activeRegion={activeRegion} onRegionClick={handleRegionClick} onCoordClick={handleCoordClick} searchQuery={searchQuery} setSearchQuery={setSearchQuery} mapCenter={mapCenter} setMapCenter={setMapCenter} showHotspots={showHotspots} setShowHotspots={setShowHotspots} showTowns={showTowns} setShowTowns={setShowTowns} clickedCoord={clickedCoord} satLoading={liveDetectLoading} satData={satData} newMiningDetections={newMiningDetections} ghanaMonitorCells={ghanaMonitorCells}/></div>
          <div style={{display:activeTab==="Classical ML"?"flex":"none",width:"100%",height:"100%"}}><ModelResultsTab latestComparison={liveDetect?.model_comparison}/></div>
          <div style={{display:activeTab==="Mining Alerts"?"flex":"none",width:"100%",height:"100%",flexDirection:"column"}}><NewMiningAreasTab detections={newMiningDetections} setActiveTab={setActiveTab} setMapCenter={setMapCenter}/></div>
<div style={{display:activeTab==="Decision Support"?"flex":"none",width:"100%",height:"100%",flexDirection:"column"}}><DecisionSupportTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} diseaseData={diseaseData} diseaseLoading={diseaseLoading} runDisease={runDisease} riskData={riskData} riskLoading={riskLoading} runRisk={runRisk} scData={scData} scLoading={scLoading} scScenario={scScenario} setScScenario={setScScenario} scIntensity={scIntensity} setScIntensity={setScIntensity} scRegion={scRegion} setScRegion={setScRegion} runScenario={runScenario} airData={airData} airLoading={airLoading} runAir={runAir} insuranceData={insuranceData} insuranceLoading={insuranceLoading} runInsurance={runInsurance} damData={damData} damLoading={damLoading} runDam={runDam}/></div>
          <div style={{display:activeTab==="Quantum ML"?"flex":"none",width:"100%",height:"100%",flexDirection:"column"}}><QuantumMLTab liveDetect={liveDetect}/></div>
          <div style={{display:activeTab==="Evidence"?"flex":"none",width:"100%",height:"100%"}}><LawyerTab lawyerData={lawyerData} lawyerLoading={lawyerLoading} runLawyer={runLawyer}/></div>
          <div style={{display:activeTab==="Monitoring"?"flex":"none",width:"100%",height:"100%",overflowY:"auto"}}><MonitoringTab monitorData={monitorData} monitorLoading={monitorLoading} runMonitor={runMonitor} dashData={dashData} dashLoading={dashLoading} loadDash={loadDash} ghanaMonitorCells={ghanaMonitorCells}/></div>
          <div style={{display:activeTab==="Training & Annotation"?"flex":"none",width:"100%",height:"100%"}}><CNNTilesTab/></div>
        </div>

        <div className="desktop-right" style={{background:PANEL,borderLeft:`1px solid ${BORDER}`,display:"flex",flexDirection:"column",overflow:"hidden",minWidth:0,width:"100%"}}>
          <div style={{padding:"10px 12px",borderBottom:`1px solid ${BORDER}`,flexShrink:0}}>
            <div style={{fontFamily:FH,fontSize:13,color:TEXT,fontWeight:"normal"}}>Analysis Summary</div>
<div style={{fontFamily:FB,fontSize:11,color:MUTED}}>{region?`${region} - ${layer.label}`:"Click any region on the map"}</div>
          </div>
          <div style={{flex:1,overflowY:"auto",padding:14}}>
            {/* LIVE SATELLITE PANEL */}
            {region&&(
<div style={{background:satData&&!satData._error&&satData.earth_engine_status==="CONNECTED - REAL SATELLITE DATA"?`${GREEN}08`:`${MUTED}08`,border:`1px solid ${satData&&!satData._error&&satData.earth_engine_status==="CONNECTED - REAL SATELLITE DATA"?GREEN+"33":BORDER}`,borderRadius:8,padding:"10px 12px",marginBottom:12}}>
                <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:satLoading||satData?6:0}}>
                  <div style={{fontFamily:FM,fontSize:9,color:GREEN,letterSpacing:".08em",display:"flex",alignItems:"center",gap:5}}>
<span style={{width:5,height:5,borderRadius:"50%",background:satLoading?AMBER:(satData&&satData.earth_engine_status==="CONNECTED - REAL SATELLITE DATA")?GREEN:MUTED,display:"inline-block",animation:satLoading?"blink 1s infinite":"none"}}/>
LIVE SATELLITE - SENTINEL-2
                  </div>
                  {satData&&satData.satellite_date&&<span style={{fontFamily:FM,fontSize:9,color:CYAN}}>{satData.satellite_date}</span>}
                </div>
                {satLoading&&<div style={{fontFamily:FB,fontSize:11,color:MUTED}}>Querying Earth Engine for latest imagery...</div>}
                {!satLoading&&satData&&satData._error&&<div style={{fontFamily:FB,fontSize:11,color:AMBER}}>Satellite check failed: {satData.message}</div>}
{!satLoading&&satData&&satData.earth_engine_status==="NOT CONNECTED"&&<div style={{fontFamily:FB,fontSize:11,color:MUTED}}>Earth Engine not connected - showing baseline data only</div>}
{!satLoading&&satData&&satData.earth_engine_status==="CONNECTED - REAL SATELLITE DATA"&&(
                  <div>
                    <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:6,marginBottom:6}}>
                      <div style={{background:P2,borderRadius:6,padding:"6px 8px"}}>
                        <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>NDVI (vegetation)</div>
                        <div style={{fontFamily:FB,fontSize:13,fontWeight:700,color:satData.ndvi_mean>0.5?GREEN:satData.ndvi_mean>0.3?"#F5C842":RED}}>{satData.ndvi_mean}</div>
                        <div style={{fontFamily:FM,fontSize:7,color:MUTED,marginTop:3,lineHeight:1.35}}>Normalized Difference Vegetation Index. Measures vegetation condition from Sentinel-2. Lower values may indicate bare or disturbed land.</div>
                        <div style={{fontFamily:FM,fontSize:7,color:CYAN,marginTop:3}}>Formula: NDVI = (B8 - B4) / (B8 + B4)</div>
                        <div style={{fontFamily:FM,fontSize:7,color:MUTED,marginTop:1}}>B8 = Near Infrared, B4 = Red band</div>
                        <div style={{fontFamily:FM,fontSize:7,color:MUTED,marginTop:3,lineHeight:1.35}}>Normalized Difference Vegetation Index. Measures vegetation condition from Sentinel-2. Lower values may indicate bare or disturbed land.</div>
                      </div>
                      <div style={{background:P2,borderRadius:6,padding:"6px 8px"}}>
                        <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Degradation gap</div>
                        <div style={{fontFamily:FB,fontSize:13,fontWeight:700,color:satData.degradation_gap>0.25?RED:GREEN}}>{satData.degradation_gap}</div>
                      </div>
                      <div style={{background:P2,borderRadius:6,padding:"6px 8px"}}>
                        <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Water area</div>
                        <div style={{fontFamily:FB,fontSize:13,fontWeight:700,color:CYAN}}>{satData.water_fraction_pct}%</div>
                      </div>
                    </div>
                    <div style={{fontFamily:FB,fontSize:11,color:satData.degradation_signal?.startsWith("YES")?AMBER:TEXT2,lineHeight:1.6}}>
{satData.degradation_signal}
                    </div>
                  </div>
                )}
              </div>
            )}
{/* TerraGuard AI_SCIENTIFIC_GUIDE_ADDED */}
<div style={{
  background:P2,
  border:`1px solid ${BORDER}`,
  borderRadius:8,
  padding:"10px 12px",
  marginTop:8,
  marginBottom:10
}}>
  <div style={{
    fontFamily:FH,
    fontSize:10,
    fontWeight:700,
    color:CYAN,
    marginBottom:8
  }}>
    HOW TO READ THE SATELLITE INDICATORS
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>NDVI - Normalized Difference Vegetation Index</b><br/>
    Measures green vegetation condition. High values generally indicate healthier vegetation; low values may indicate bare, built-up or disturbed land.<br/>
    <span style={{color:CYAN}}>Formula: (B8 - B4) / (B8 + B4)</span><br/>
    B8 = Near Infrared, B4 = Red.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>BSI - Bare Soil Index</b><br/>
    Highlights exposed soil and bare ground. Increased bare soil can occur after vegetation clearing, excavation or mining-related disturbance.<br/>
    <span style={{color:CYAN}}>Formula: ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))</span><br/>
    B11 = SWIR, B4 = Red, B8 = NIR, B2 = Blue.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>MNDWI - Modified Normalized Difference Water Index</b><br/>
    Highlights surface water and moisture-related features using green and short-wave infrared reflectance.<br/>
    <span style={{color:CYAN}}>Formula: (B3 - B11) / (B3 + B11)</span><br/>
    B3 = Green, B11 = SWIR.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>Degradation Gap</b><br/>
    Measures the contrast between the average vegetation condition and the more degraded portion of the selected area. A larger gap indicates stronger internal vegetation disturbance.<br/>
    <span style={{color:CYAN}}>Formula: NDVI Mean - NDVI 10th Percentile</span>
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>Iron Oxide Ratio</b><br/>
    Highlights exposed surfaces with stronger iron-related spectral characteristics. It is a supporting geological indicator and does not prove mineral extraction.<br/>
    <span style={{color:CYAN}}>TerraGuard AI ratio: B4 / B2</span><br/>
    B4 = Red, B2 = Blue.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6}}>
    <b style={{color:TEXT}}>Water Area</b><br/>
    Percentage of the analysed satellite pixels identified as water-like surface. TerraGuard AI derives this from Sentinel-2 water-sensitive spectral information, including MNDWI-related signals.
  </div>

  <div style={{
    fontFamily:FM,
    fontSize:8,
    color:AMBER,
    marginTop:9,
    lineHeight:1.5
  }}>
    Important: No single spectral index proves mining. TerraGuard AI combines several indicators and model outputs to identify mining-like surface disturbance.
  </div>
</div>

{/* LIVE DETECTION PANEL - shows when clicking map */}
            {(liveDetectLoading||liveDetect)&&(
              <div style={{background:`${PURPLE}08`,border:`1px solid ${PURPLE}33`,borderRadius:8,padding:"10px 12px",marginBottom:12}}>
                <div style={{fontFamily:FM,fontSize:9,color:PURPLE,letterSpacing:".08em",marginBottom:6,display:"flex",alignItems:"center",gap:5}}>
                  <span style={{width:5,height:5,borderRadius:"50%",background:liveDetectLoading?AMBER:PURPLE,display:"inline-block",animation:liveDetectLoading?"blink 1s infinite":"none"}}/>
                  LIVE SATELLITE ANALYSIS
                  {liveDetect&&liveDetect.imagery&&<span style={{color:CYAN,marginLeft:6}}>{liveDetect.imagery.current_image_date}</span>}
                </div>
                {liveDetectLoading&&<div style={{fontFamily:FB,fontSize:11,color:MUTED}}>Running ML analysis... (20-30 seconds)</div>}
                {!liveDetectLoading&&liveDetect&&!liveDetect._error&&(
                  <div>
                    {/* Supervisor comparison: GEE baseline + RF + XGBoost + MLP */}
                    <ModelComparisonPanel comparison={liveDetect.model_comparison}/>

                    {/* Water Contamination */}
                    <div style={{background:P2,borderRadius:7,padding:"8px 10px",marginBottom:8}}>
                      <div style={{fontFamily:FM,fontSize:8,color:CYAN,marginBottom:4,letterSpacing:".06em"}}>WATER CONTAMINATION PROXY</div>
                      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:6,marginBottom:6}}>
                        <div>
                          <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Turbidity proxy</div>
                          <div style={{fontFamily:FB,fontSize:12,fontWeight:700,color:liveDetect.water_contamination?.turbidity_proxy_ntu>200?RED:GREEN}}>{liveDetect.water_contamination?.turbidity_proxy_ntu} NTU</div>
                        </div>
                        <div>
                          <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Mercury proxy</div>
                          <div style={{fontFamily:FB,fontSize:12,fontWeight:700,color:liveDetect.water_contamination?.mercury_proxy_mgl>0.01?RED:GREEN}}>{liveDetect.water_contamination?.mercury_proxy_mgl} mg/L</div>
                        </div>
                        <div>
<div style={{fontFamily:FM,fontSize:8,color:MUTED}}>x WHO limit</div>
<div style={{fontFamily:FB,fontSize:12,fontWeight:700,color:liveDetect.water_contamination?.mercury_proxy_times_who>5?RED:GREEN}}>{liveDetect.water_contamination?.mercury_proxy_times_who}x</div>
                        </div>
                      </div>
<div style={{fontFamily:FM,fontSize:8,color:AMBER}}>PROXY - Not a direct chemical measurement. Water testing required.</div>
                    </div>

                    {/* Health Risk */}
                    <div style={{background:P2,borderRadius:7,padding:"8px 10px",marginBottom:8}}>
                      <div style={{fontFamily:FM,fontSize:8,color:GREEN,marginBottom:4,letterSpacing:".06em"}}> HEALTH RISK FROM SATELLITE</div>
                      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:6}}>
                        <div>
                          <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Outbreak probability</div>
                          <div style={{fontFamily:FB,fontSize:14,fontWeight:700,color:liveDetect.health_risk?.outbreak_probability_30days_pct>50?RED:AMBER}}>{liveDetect.health_risk?.outbreak_probability_30days_pct}%</div>
                        </div>
                        <div>
                          <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>Neurological risk</div>
                          <div style={{fontFamily:FB,fontSize:14,fontWeight:700,color:liveDetect.health_risk?.neurological_risk_pct>50?RED:GREEN}}>{liveDetect.health_risk?.neurological_risk_pct}%</div>
                        </div>
                      </div>
                    </div>

                    {/* Change period */}
                    <div style={{fontFamily:FM,fontSize:9,color:MUTED,lineHeight:1.6}}>
Change detection: <span style={{color:CYAN}}>{liveDetect.imagery?.baseline_image_date}</span> -> <span style={{color:CYAN}}>{liveDetect.imagery?.current_image_date}</span><br/>
                      Indices used: BSI, MNDWI, Iron Oxide Ratio, Clay Mineral Ratio, NDVI Change<br/>
                      <span style={{color:GREEN}}>All calculated live from Sentinel-2 satellite pixels</span>
                    </div>

                    <div style={{
  background:P2,
  border:`1px solid ${BORDER}`,
  borderRadius:8,
  padding:"10px 12px",
  marginTop:10,
  marginBottom:10
}}>
  <div style={{
    fontFamily:FH,
    fontSize:10,
    fontWeight:700,
    color:AMBER,
    marginBottom:8
  }}>
    HOW TO READ THE ENVIRONMENTAL RISK VALUES
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>Turbidity Proxy</b><br/>
    Satellite-derived screening indicator for water cloudiness or suspended material. NTU means Nephelometric Turbidity Units. This is not a laboratory turbidity measurement.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>Mercury Risk Proxy</b><br/>
    A model-based contamination-risk indicator inferred from environmental and spectral conditions. Sentinel-2 does not directly measure mercury concentration. Laboratory water testing is required for confirmation.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6,marginBottom:7}}>
    <b style={{color:TEXT}}>Outbreak Probability</b><br/>
    Environmental screening score representing conditions associated with elevated health risk. It is not confirmation that a disease outbreak exists.
  </div>

  <div style={{fontFamily:FB,fontSize:9,color:TEXT2,lineHeight:1.6}}>
    <b style={{color:TEXT}}>Neurological Risk Score</b><br/>
    Environmental risk-screening score associated with contamination-related indicators. It is not a medical diagnosis and does not represent the percentage of people with neurological disease.
  </div>

  <div style={{
    fontFamily:FM,
    fontSize:8,
    color:AMBER,
    marginTop:9,
    lineHeight:1.5
  }}>
    PROXY WARNING: These values support environmental screening and prioritisation. Chemical contamination and human-health impacts require field sampling, laboratory analysis and appropriate health investigation.
  </div>
</div>

{/* Actions */}
                    {liveDetect.what_to_do_next&&(
                      <div style={{marginTop:8}}>
                        <div style={{fontFamily:FM,fontSize:8,color:MUTED,marginBottom:6,letterSpacing:".06em"}}>RECOMMENDED ACTIONS</div>
                        {liveDetect.what_to_do_next.map((a,i)=>(
                          <div key={i} style={{display:"flex",gap:7,padding:"5px 8px",background:BG,borderRadius:5,marginBottom:4}}>
<span style={{color:CYAN,flexShrink:0,fontSize:10}}>-></span>
                            <span style={{fontFamily:FB,fontSize:10,color:TEXT2,lineHeight:1.5}}>{a}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {!liveDetectLoading&&liveDetect&&liveDetect._error&&(
                  <div style={{fontFamily:FB,fontSize:11,color:AMBER}}>Detection error: {liveDetect._error}</div>
                )}
              </div>
            )}
            {loading&&<Spinner label={"Analysing "+(region||"region")+"..."}/>}
            {!loading&&!prediction&&(
              <div style={{display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",minHeight:250,gap:12,textAlign:"center",padding:16}}>
<div style={{fontSize:40,opacity:.15}}></div>
                <div style={{fontFamily:FH,fontSize:16,color:"rgba(216,232,255,.3)",fontWeight:"normal"}}>Select a region</div>
              </div>
            )}
            {!loading&&prediction&&!prediction._error&&(
              <div>
                <div style={{display:"flex",gap:5,flexWrap:"wrap",marginBottom:10}}>
                  <Tag label={prediction.severity} color={SEV_C[prediction.severity]} bg={SEV_BG[prediction.severity]}/>
                  <Tag label={prediction.confidence} color={CYAN}/>
                </div>
                <div style={{fontFamily:FH,fontSize:16,lineHeight:1.35,marginBottom:5,color:TEXT,fontWeight:"normal"}}>{prediction.title}</div>
                <div style={{fontFamily:FB,fontSize:12,color:TEXT2,marginBottom:12,lineHeight:1.65}}>{prediction.subtitle}</div>
                <div style={{fontFamily:FB,fontSize:12,color:TEXT,lineHeight:1.8,marginBottom:12,padding:"10px 12px",background:P2,borderRadius:7,borderLeft:`3px solid ${CYAN}`}}>{prediction.analysis}</div>
                <Label text="KEY FINDINGS"/>
                {(prediction.findings||[]).map((f,i)=>(
                  <div key={i} style={{display:"flex",gap:8,padding:"7px 10px",background:P2,borderRadius:6,marginBottom:5}}>
                    <div style={{width:6,height:6,borderRadius:"50%",flexShrink:0,marginTop:4,background:{critical:RED,high:AMBER,medium:"#F5C842",low:GREEN}[f.severity]||CYAN}}/>
                    <div style={{fontFamily:FB,fontSize:12,color:TEXT,lineHeight:1.6}}>{f.text}</div>
                  </div>
                ))}
                {prediction.roleSpecificInsight&&(
                  <div style={{background:`${role.color}0a`,border:`1px solid ${role.color}22`,borderRadius:7,padding:"9px 11px",marginTop:10}}>
                    <Label text={`FOR ${role.label.toUpperCase()}`} color={role.color}/>
                    <div style={{fontFamily:FB,fontSize:12,color:TEXT,lineHeight:1.7}}>{prediction.roleSpecificInsight}</div>
                  </div>
                )}
                <Label text="RECOMMENDED ACTIONS"/>
                {(prediction.immediateActions||[]).map((a,i)=>(
                  <div key={i} style={{padding:"7px 10px",borderRadius:6,border:`1px solid ${BORDER}`,background:P2,color:TEXT,fontSize:12,fontFamily:FB,marginBottom:5,display:"flex",alignItems:"flex-start",gap:8}}>
                    <span>{["","",""][i]}</span>{a}
                  </div>
                ))}
              </div>
            )}
          </div>
          <div style={{borderTop:`1px solid ${BORDER}`,padding:"8px 10px",flexShrink:0}}>
            <Label text="AREA QUERY"/>
            <div style={{display:"flex",gap:6}}>
              <input value={customQ} onChange={e=>setCustomQ(e.target.value)} onKeyDown={e=>{if(e.key==="Enter"&&customQ.trim()){runPrediction(region||"Ghana",layer,role,customQ);setCustomQ("");}}} placeholder="Enter a question about the selected area..." style={{flex:1,background:P2,border:`1px solid ${BORDER}`,borderRadius:6,padding:"7px 9px",color:TEXT,fontSize:12,outline:"none",fontFamily:FB}}/>
              <button onClick={()=>{if(customQ.trim()){runPrediction(region||"Ghana",layer,role,customQ);setCustomQ("");}}} style={{background:`linear-gradient(135deg,${CYAN},#0099BB)`,border:"none",borderRadius:6,padding:"7px 12px",color:BG,fontWeight:600,fontSize:12,cursor:"pointer",fontFamily:FB}}>Ask</button>
            </div>
          </div>
        </div>
      </div>

{/* MOBILE BOTTOM PANEL - Map tab only */}
      {activeTab==="Map"&&(
      <div className="mobile-bottom">
        {/* Search bar */}
        <div style={{padding:"8px 10px",borderBottom:`1px solid ${BORDER}`,display:"flex",gap:6}}>
          <input value={searchQuery} onChange={e=>setSearchQuery(e.target.value)} placeholder="Search town or region..."
            style={{flex:1,background:P2,border:`1px solid ${CYAN}33`,borderRadius:6,padding:"7px 10px",color:TEXT,fontSize:13,outline:"none",fontFamily:FB}}/>
          <button onClick={()=>{const q=searchQuery.toLowerCase();const town=GHANA_TOWNS.find(t=>t.name.toLowerCase().includes(q));const reg=Object.entries(REGION_COORDS).find(([k])=>k.toLowerCase().includes(q));if(town){setMapCenter([town.lat,town.lng,13]);handleCoordClick(town.lat,town.lng,town.name);}else if(reg){setMapCenter([reg[1].lat,reg[1].lng,10]);handleRegionClick(reg[0]);}}}
            style={{background:CYAN,border:"none",borderRadius:6,padding:"7px 14px",color:BG,fontSize:13,fontWeight:700,cursor:"pointer"}}>Go</button>
        </div>

        {/* Region buttons */}
        <div style={{padding:"8px 10px",borderBottom:`1px solid ${BORDER}`}}>
          <div style={{fontFamily:FM,fontSize:9,color:MUTED,marginBottom:5,letterSpacing:".06em",textTransform:"uppercase"}}>Tap Region</div>
          <div style={{display:"flex",gap:4,flexWrap:"wrap"}}>
            {REGIONS.map(r=>(
              <button key={r.name} onClick={()=>handleRegionClick(r.name)}
                style={{padding:"5px 9px",borderRadius:5,border:`1px solid ${activeRegion===r.name?CYAN:BORDER2}`,background:activeRegion===r.name?`${CYAN}15`:"transparent",color:activeRegion===r.name?CYAN:MUTED,fontSize:11,fontFamily:FB,cursor:"pointer"}}>
                {r.name.replace(' Region','')}
              </button>
            ))}
          </div>
        </div>

        {/* Live detection */}
        {liveDetectLoading&&<div style={{padding:"12px 10px",display:"flex",alignItems:"center",gap:8}}><span style={{width:6,height:6,borderRadius:"50%",background:AMBER,display:"inline-block",animation:"blink 1s infinite"}}/><span style={{fontFamily:FB,fontSize:12,color:MUTED}}>Running satellite detection... 20-30 seconds</span></div>}
        {!liveDetectLoading&&liveDetect&&!liveDetect._error&&(
          <div style={{padding:"10px 12px",borderBottom:`1px solid ${BORDER}`}}>
<div style={{fontFamily:FM,fontSize:9,color:PURPLE,marginBottom:8,letterSpacing:".06em"}}>LIVE DETECTION - {liveDetect.imagery?.current_image_date} - {liveDetect.location}</div>
            <LiveResearchModelPanel liveDetect={liveDetect}/>
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:6,marginBottom:8}}>
              {[["Mining Score",liveDetect.mining_detection?.score,"/100",liveDetect.mining_detection?.score>70?RED:liveDetect.mining_detection?.score>40?AMBER:GREEN],["Mercury Proxy",liveDetect.water_contamination?.mercury_proxy_mgl,"mg/L",liveDetect.water_contamination?.mercury_proxy_mgl>0.01?RED:GREEN],["Outbreak Risk",liveDetect.health_risk?.outbreak_probability_30days_pct,"%",liveDetect.health_risk?.outbreak_probability_30days_pct>50?RED:AMBER]].map(([label,val,unit,col])=>(
                <div key={label} style={{background:P2,borderRadius:6,padding:"7px 8px",textAlign:"center"}}>
                  <div style={{fontFamily:FM,fontSize:8,color:MUTED,marginBottom:2}}>{label}</div>
                  <div style={{fontFamily:FB,fontSize:16,fontWeight:700,color:col}}>{val}</div>
                  <div style={{fontFamily:FM,fontSize:8,color:MUTED}}>{unit}</div>
                </div>
              ))}
            </div>
            <div style={{fontFamily:FB,fontSize:11,color:TEXT2,lineHeight:1.5}}>{liveDetect.mining_detection?.classification}</div>
          </div>
        )}

        {/* Prediction */}
        {loading&&<div style={{padding:12}}><Spinner label="Analysing..."/></div>}
        {!loading&&prediction&&!prediction._error&&(
          <div style={{padding:"10px 12px"}}>
            <div style={{display:"flex",gap:5,flexWrap:"wrap",marginBottom:8}}>
              <Tag label={prediction.severity} color={SEV_C[prediction.severity]} bg={SEV_BG[prediction.severity]}/>
              <Tag label={prediction.confidence} color={CYAN}/>
            </div>
            <div style={{fontFamily:FH,fontSize:14,color:TEXT,marginBottom:6,fontWeight:"normal",lineHeight:1.4}}>{prediction.title}</div>
            <div style={{fontFamily:FB,fontSize:11,color:TEXT,lineHeight:1.7,padding:"8px 10px",background:P2,borderRadius:7,borderLeft:`3px solid ${CYAN}`,marginBottom:8}}>{prediction.analysis}</div>
            {(prediction.findings||[]).slice(0,2).map((f,i)=>(
              <div key={i} style={{display:"flex",gap:8,padding:"6px 10px",background:P2,borderRadius:6,marginBottom:5}}>
                <div style={{width:6,height:6,borderRadius:"50%",flexShrink:0,marginTop:4,background:{critical:RED,high:AMBER,medium:"#F5C842",low:GREEN}[f.severity]||CYAN}}/>
                <div style={{fontFamily:FB,fontSize:11,color:TEXT,lineHeight:1.6}}>{f.text}</div>
              </div>
            ))}
          </div>
        )}
        {!loading&&!prediction&&!liveDetect&&(
          <div style={{padding:"20px 12px",textAlign:"center"}}>
            <div style={{fontFamily:FB,fontSize:13,color:MUTED,marginBottom:4}}>Tap a region or anywhere on the map</div>
            <div style={{fontFamily:FM,fontSize:10,color:MUTED}}>Live satellite analysis will appear here</div>
          </div>
        )}
        <div style={{height:20}}/>
      </div>
      )}

{/* MOBILE NON-MAP TABS - full screen content */}
      {activeTab!=="Map"&&(
      <div className="mobile-fullscreen-tab">
        <style>{`@media(max-width:768px){.mobile-fullscreen-tab{display:flex!important;position:fixed;top:64px;left:0;right:0;bottom:0;z-index:500;background:#040D1A;overflow-y:auto;-webkit-overflow-scrolling:touch;flex-direction:column;}} @media(min-width:769px){.mobile-fullscreen-tab{display:none!important;}}`}</style>
        {activeTab==="Model Results"&&<ModelResultsTab latestComparison={liveDetect?.model_comparison}/>}
        {activeTab==="Decision Support"&&<DecisionSupportTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} diseaseData={diseaseData} diseaseLoading={diseaseLoading} runDisease={runDisease} riskData={riskData} riskLoading={riskLoading} runRisk={runRisk} scData={scData} scLoading={scLoading} scScenario={scScenario} setScScenario={setScScenario} scIntensity={scIntensity} setScIntensity={setScIntensity} scRegion={scRegion} setScRegion={setScRegion} runScenario={runScenario} airData={airData} airLoading={airLoading} runAir={runAir} insuranceData={insuranceData} insuranceLoading={insuranceLoading} runInsurance={runInsurance} damData={damData} damLoading={damLoading} runDam={runDam}/>}
        {activeTab==="Quantum"&&<QuantumHubTab activeRegion={activeRegion} setActiveRegion={setActiveRegion} qData={qData} qLoading={qLoading} qType={qType} setQType={setQType} runQuantum={runQuantum} criminalData={criminalData} criminalLoading={criminalLoading} runCriminal={runCriminal}/>}
        {activeTab==="Evidence"&&<LawyerTab lawyerData={lawyerData} lawyerLoading={lawyerLoading} runLawyer={runLawyer}/>}
        {activeTab==="Monitoring"&&<MonitoringTab monitorData={monitorData} monitorLoading={monitorLoading} runMonitor={runMonitor} dashData={dashData} dashLoading={dashLoading} loadDash={loadDash} ghanaMonitorCells={ghanaMonitorCells}/>}
        
        
        {activeTab==="Training & Annotation"&&<CNNTilesTab/>}
      </div>
      )}


      {showRoleModal&&(
        <div onClick={()=>setShowRoleModal(false)} style={{position:"fixed",inset:0,background:"rgba(3,10,20,.9)",backdropFilter:"blur(12px)",zIndex:1000,display:"flex",alignItems:"center",justifyContent:"center",padding:20}}>
          <div onClick={e=>e.stopPropagation()} style={{background:PANEL,border:`1px solid ${BORDER}`,borderRadius:14,padding:24,width:580,maxWidth:"95vw",position:"relative"}}>
<button onClick={()=>setShowRoleModal(false)} style={{position:"absolute",top:12,right:12,background:"transparent",border:"none",color:MUTED,fontSize:18,cursor:"pointer"}}>x</button>
            <div style={{fontFamily:FH,fontSize:18,marginBottom:5,color:TEXT,fontWeight:"normal"}}>Select Your Role</div>
            <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:8,marginTop:18}}>
              {ROLES.map(r=>(
                <div key={r.key} onClick={()=>handleRoleSelect(r)} style={{background:role.key===r.key?`${CYAN}0e`:P2,border:`1px solid ${role.key===r.key?CYAN:BORDER}`,borderRadius:10,padding:14,cursor:"pointer"}}>
                  <div style={{fontSize:22,marginBottom:7}}>{r.icon}</div>
                  <div style={{fontFamily:FH,fontSize:13,marginBottom:4,color:TEXT,fontWeight:"normal"}}>{r.label}</div>
                  <div style={{fontFamily:FB,fontSize:10,color:MUTED,lineHeight:1.5}}>{r.desc}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;




