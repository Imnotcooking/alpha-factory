import type { IndustryChain, IndustryEdge } from "./company-relationships";

export const filing = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm";
const cloud = "https://cloud.google.com/blog/products/compute/introducing-a4-vms-powered-by-nvidia-b200-gpu-aka-blackwell";
const coreweave = "https://nvidianews.nvidia.com/news/nvidia-and-coreweave-strengthen-collaboration-to-accelerate-buildout-of-ai-factories";
const amd = "https://newsroom.amd.com/news/amd-unveils-vision-for-an-open-ai-ecosystem-detai/";
const report24 = "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm";
const report23 = "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm";
const arm = "https://newsroom.arm.com/news/redefining-the-global-computing-infrastructure-with-next-generation-arm-neoverse-platforms";
const asml = "https://www.investor.asml.com/news-releases/news-release-details/asml-and-tsmc-announce-initiative-pioneer-industry-transition-large-format-photomasks-high-na-euv";
const deployed = "https://investors.coreweave.com/news/news-details/2025/CoreWeave-Becomes-First-Hyperscaler-to-Deploy-NVIDIA-GB300-NVL72-Platform/default.aspx";
const openai = "https://openai.com/index/accelerating-the-next-phase-ai/";
const reported = [
  { year: "FY2022", date: "2022-01-30", revenue: 26914, operating: 10041, net: 9752, cashFlow: 9108, debt: 10946,
    incomeSource: report24, debtSource: report23 },
  { year: "FY2023", date: "2023-01-29", revenue: 26974, operating: 4224, net: 4368, cashFlow: 5641, debt: 10953,
    incomeSource: report24, debtSource: report24 },
  { year: "FY2024", date: "2024-01-28", revenue: 60922, operating: 32972, net: 29760, cashFlow: 28090, debt: 9709,
    incomeSource: filing, debtSource: report24 },
  { year: "FY2025", date: "2025-01-26", revenue: 130497, operating: 81453, net: 72880, cashFlow: 64089, debt: 8463,
    incomeSource: filing, debtSource: filing },
  { year: "FY2026", date: "2026-01-25", revenue: 215938, operating: 130387, net: 120067, cashFlow: 102718, debt: 8468,
    incomeSource: filing, debtSource: filing },
];
export const priorRevenueSource = report23;
export const filingDate = (url: string) => ({ [report23]:"2023-02-24", [report24]:"2024-02-21", [filing]:"2026-02-25" })[url];
export const financials = reported.map((year,i) => ({
  ...year, margin: year.net / year.revenue, growth: year.revenue / (reported[i-1]?.revenue ?? 16675) - 1,
}));

function supplier(id: string, from: string, fromStage: string, label: string): IndustryEdge {
  return {id, from, fromStage, to:"nvda", toStage:"design", role:"supplier", kind:"supply",
    label, source:filing, date:"2026-02-25", status:"verified", direct:true};
}
export const nvidiaChain: IndustryChain = {
  focus:"nvda", curated_only:true,
  stages:{
    lithography:{label:"Lithography collaboration",sector:"Equipment",order:0,track:"main"},
    architecture:{label:"CPU architecture",sector:"Semiconductors",order:1,track:"main"},
    fabrication:{label:"Wafer fabrication",sector:"Semiconductors",order:1,track:"main"},
    memory:{label:"Memory supply",sector:"Semiconductors",order:2,track:"main"},
    design:{label:"Accelerator design",sector:"Semiconductors",order:3,track:"main"},
    assembly:{label:"Systems integration",sector:"Infrastructure",order:4,track:"main"},
    cloud:{label:"Cloud deployment",sector:"Infrastructure",order:5,track:"main"},
    workloads:{label:"Compute customers",sector:"Software",order:6,track:"main"},
    support:{label:"Infrastructure support",sector:"Infrastructure",order:4,track:"support"},
    alternatives:{label:"Competing accelerators",sector:"Semiconductors",order:5,track:"support"},
  },
  nodes:[
    {id:"nvda",name:"NVIDIA",ticker:"NVDA",listing:"Nasdaq"},
    {id:"arm",name:"Arm",ticker:"ARM",listing:"Nasdaq"},
    {id:"asml",name:"ASML",ticker:"ASML",listing:"Nasdaq"},
    {id:"dell",name:"Dell Technologies",ticker:"DELL",listing:"NYSE"},
    {id:"switch",name:"Switch",ticker:"",listing:"Data-center operator"},
    {id:"vertiv",name:"Vertiv",ticker:"VRT",listing:"NYSE"},
    {id:"openai",name:"OpenAI",ticker:"",listing:"Private company"},
    {id:"tsm",name:"TSMC",ticker:"TSM",listing:"NYSE ADR"},
    {id:"samsung",name:"Samsung Electronics",ticker:"005930",listing:"KRX"},
    {id:"sk",name:"SK hynix",ticker:"000660",listing:"KRX"},
    {id:"micron",name:"Micron Technology",ticker:"MU",listing:"Nasdaq"},
    {id:"google",name:"Google Cloud",ticker:"GOOGL",listing:"Alphabet"},
    {id:"coreweave",name:"CoreWeave",ticker:"CRWV",listing:"Nasdaq"},
    {id:"amd",name:"AMD",ticker:"AMD",listing:"Nasdaq"},
  ],
  edges:[
    {id:"arm-grace",from:"arm",to:"nvda",fromStage:"architecture",toStage:"design",role:"supplier",kind:"design",
      label:"Grace CPU uses Arm Neoverse V2",source:arm,date:"2022-09-14",status:"verified",direct:true},
    {id:"asml-tsmc",from:"asml",to:"tsm",fromStage:"lithography",toStage:"fabrication",role:"supplier",kind:"research",
      label:"Announced High NA photomask initiative",source:asml,date:"2026-09-08",status:"proposed",direct:false},
    supplier("tsm-foundry","tsm","fabrication","Named wafer foundry"),
    supplier("samsung-foundry","samsung","fabrication","Named wafer foundry"),
    supplier("samsung-memory","samsung","memory","Named memory supplier"),
    supplier("sk-memory","sk","memory","Named memory supplier"),
    supplier("micron-memory","micron","memory","Named memory supplier"),
    {id:"google-a4",from:"nvda",to:"google",fromStage:"design",toStage:"cloud",role:"customer",kind:"deployment",
      label:"B200-powered Google Cloud A4 preview",source:cloud,date:"2025-01-31",status:"verified",direct:false,core_for_focus:true},
    {id:"nvda-dell",from:"nvda",to:"dell",fromStage:"design",toStage:"assembly",role:"customer",kind:"deployment",
      label:"Dell collaborated on NVIDIA GB300 system rollout",source:deployed,date:"2025-07-03",status:"verified",direct:false},
    {id:"dell-coreweave",from:"dell",to:"coreweave",fromStage:"assembly",toStage:"cloud",role:"customer",kind:"deployment",
      label:"Dell helped build CoreWeave’s initial GB300 deployment",source:deployed,date:"2025-07-03",status:"verified",direct:false},
    {id:"switch-coreweave",from:"switch",to:"coreweave",fromStage:"support",toStage:"cloud",role:"supplier",kind:"deployment",
      label:"Named collaborator on the initial CoreWeave deployment",source:deployed,date:"2025-07-03",status:"verified",direct:false},
    {id:"vertiv-coreweave",from:"vertiv",to:"coreweave",fromStage:"support",toStage:"cloud",role:"supplier",kind:"deployment",
      label:"Named collaborator on the initial CoreWeave deployment",source:deployed,date:"2025-07-03",status:"verified",direct:false},
    {id:"coreweave-openai",from:"coreweave",to:"openai",fromStage:"cloud",toStage:"workloads",role:"customer",kind:"compute",
      label:"OpenAI lists CoreWeave among its cloud providers",source:openai,date:"2026-03-31",status:"verified",direct:false},
    {id:"coreweave-platform",from:"nvda",to:"coreweave",fromStage:"design",toStage:"cloud",role:"customer",kind:"deployment",
      label:"Announced expanded infrastructure collaboration",source:coreweave,date:"2026-01-26",status:"proposed",direct:false,core_for_focus:true},
    {id:"amd-alternative",from:"nvda",to:"amd",fromStage:"design",toStage:"alternatives",role:"competitor",kind:"rivalry",
      label:"MI350 is a product-market alternative (analysis)",source:amd,date:"2025-06-12",status:"proposed",direct:false},
  ],
  documented_paths:[["tsm-foundry"],["samsung-foundry"],["samsung-memory"],["sk-memory"],["micron-memory"],["google-a4"],["coreweave-platform"],["arm-grace"],["nvda-dell","dell-coreweave"]],
  labels:{"google-a4":"A4 preview"},
};
export const competitiveContext = {
  source:amd, date:"2025-06-12",
  description:"AMD positions its MI350 accelerators for AI and high-performance computing. Product-market comparison is an analytical classification.",
};
