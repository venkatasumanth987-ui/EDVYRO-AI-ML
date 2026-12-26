/* Exact inference for the selected fitted logistic pipeline. */
function probability(data,m) {
  let vector=[];
  for(let i=0;i<m.numeric.length;i++){
    let val=data[m.numeric[i]];
    if(val===null||val===undefined||val==="") val=m.medians[i];
    vector.push((Number(val)-m.means[i])/m.scales[i]);
  }
  for(let i=0;i<m.categorical.length;i++){
    let val=data[m.categorical[i]];
    if(val===null||val===undefined||val==="") val=m.modes[i];
    for(const cat of m.categories[i]) vector.push(val===cat?1:0);
  }
  let logit=m.intercept;
  for(let i=0;i<vector.length;i++) logit+=vector[i]*m.coefficients[i];
  return 1/(1+Math.exp(-logit));
}
function reasonEffects(data,m){
 const p=probability(data,m);
 return [...m.numeric,...m.categorical].map(feature=>({feature,label:m.labels[feature],actual:data[feature],reference:m.reference[feature],delta:p-probability({...data,[feature]:m.reference[feature]},m)})).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta)).slice(0,3);
}
if(typeof module!=="undefined")module.exports={probability,reasonEffects};
