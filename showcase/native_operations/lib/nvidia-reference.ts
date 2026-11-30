import type { IndustryChain, IndustryEdge } from "./company-relationships";

export const filing = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm";
const cloud = "https://cloud.google.com/blog/products/compute/introducing-a4-vms-powered-by-nvidia-b200-gpu-aka-blackwell";
const coreweave = "https://nvidianews.nvidia.com/news/nvidia-and-coreweave-strengthen-collaboration-to-accelerate-buildout-of-ai-factories";
const amd = "https://newsroom.amd.com/news/amd-unveils-vision-for-an-open-ai-ecosystem-detai/";
export const financials = [
  { year: "FY2024", date: "2024-01-28", revenue: 60922, operating: 32972, net: 29760 },
  { year: "FY2025", date: "2025-01-26", revenue: 130497, operating: 81453, net: 72880 },
  { year: "FY2026", date: "2026-01-25", revenue: 215938, operating: 130387, net: 120067 },
];

function supplier(id: string, from: string, fromStage: string, label: string): IndustryEdge {
  return {id, from, fromStage, to:"nvda", toStage:"design", role:"supplier", kind:"supply",
    label, source:filing, date:"2026-02-25", status:"verified", direct:true};
}
export const nvidiaChain: IndustryChain = {
  focus:"nvda", curated_only:true,
  stages:{
    fabrication:{label:"Wafer fabrication",sector:"Semiconductors",order:1,track:"main"},
    memory:{label:"Memory supply",sector:"Semiconductors",order:2,track:"main"},
    design:{label:"Accelerator design",sector:"Semiconductors",order:3,track:"main"},
    cloud:{label:"Cloud deployment",sector:"Infrastructure",order:4,track:"main"},
    alternatives:{label:"Competing accelerators",sector:"Semiconductors",order:5,track:"support"},
  },
  nodes:[
    {id:"nvda",name:"NVIDIA",ticker:"NVDA",listing:"Nasdaq"},
    {id:"tsm",name:"TSMC",ticker:"TSM",listing:"NYSE ADR"},
    {id:"samsung",name:"Samsung Electronics",ticker:"005930",listing:"KRX"},
    {id:"sk",name:"SK hynix",ticker:"000660",listing:"KRX"},
    {id:"micron",name:"Micron Technology",ticker:"MU",listing:"Nasdaq"},
    {id:"google",name:"Google Cloud",ticker:"GOOGL",listing:"Alphabet"},
    {id:"coreweave",name:"CoreWeave",ticker:"CRWV",listing:"Nasdaq"},
    {id:"amd",name:"AMD",ticker:"AMD",listing:"Nasdaq"},
  ],
  edges:[
    supplier("tsm-foundry","tsm","fabrication","Named wafer foundry"),
    supplier("samsung-foundry","samsung","fabrication","Named wafer foundry"),
    supplier("samsung-memory","samsung","memory","Named memory supplier"),
    supplier("sk-memory","sk","memory","Named memory supplier"),
    supplier("micron-memory","micron","memory","Named memory supplier"),
    {id:"google-a4",from:"nvda",to:"google",fromStage:"design",toStage:"cloud",role:"customer",kind:"deployment",
      label:"B200-powered Google Cloud A4 preview",source:cloud,date:"2025-01-31",status:"verified",direct:false,core_for_focus:true},
    {id:"coreweave-platform",from:"nvda",to:"coreweave",fromStage:"design",toStage:"cloud",role:"customer",kind:"deployment",
      label:"Announced expanded infrastructure collaboration",source:coreweave,date:"2026-01-26",status:"proposed",direct:false,core_for_focus:true},
    {id:"amd-alternative",from:"nvda",to:"amd",fromStage:"design",toStage:"alternatives",role:"competitor",kind:"rivalry",
      label:"MI350 is a product-market alternative (analysis)",source:amd,date:"2025-06-12",status:"proposed",direct:false},
  ],
  documented_paths:[["tsm-foundry"],["samsung-foundry"],["samsung-memory"],["sk-memory"],["micron-memory"],["google-a4"],["coreweave-platform"]],
  labels:{"google-a4":"A4 preview"},
};
export const competitiveContext = {
  source:amd, date:"2025-06-12",
  description:"AMD positions its MI350 accelerators for AI and high-performance computing. Product-market comparison is an analytical classification.",
};
