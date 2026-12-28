// The local walkthrough injects this function in place of the City transport.
// Deliberately omit a fetch fallback, even for invalid selections.
const checkCity=async(key,consent,signal)=>{
  const cases=[
    ["Pothole","open",1200,"Deep hole on road"],
    ["Street Light Outage","open",43200,""],
    ["Park Groundskeeping","closed",1800,""],
    ["Fallen Tree or Branches","transferred",1800,""],
    ["Sidewalk Repair","reopened",1800,""],
    ["Pothole","open",60,""],
    ["Other fictional service","open",900,""]
  ];
  const item=cases.find((_,index)=>policy.canonical(String(index+1).padStart(6,"0"))===key);
  if(signal.aborted||!item)throw new Error("unavailable");
  const [service,status,seconds,description]=item,now=Date.now();
  const row={service_request_id:key,service_name:service,requested_datetime:new Date(now-seconds*1000).toISOString(),
             status,description};
  return {...policy.project(JSON.stringify([row]),key,now,consent),received:now};
};
