"""Append matched-frame diagnostics to the private V8 review without changing it."""
import json
import sys
from pathlib import Path

def compact(d):
    methods = ('V6','DIS','Farneback','NCC')
    rows = []
    for r in d['B70']:
        spans = [r['parts'][k] for k in ('approach','outer','wall')]
        votes = [[part[m]['votes'] for m in methods] for part in spans]
        counts = [[part['V6'][w]['n'] for w in ['near','earlier']] for part in spans]
        rows.append([r['xy'],votes,counts])
    pairs = {k:[len(v['frames']),[v['both_positive'][m] for m in methods]] for k,v in d['B54'].items()}
    return dict(rows=rows,pairs=pairs)


def render(base, data):
    extra = """
<style>
#matched table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.35;text-align:center;font-variant-numeric:tabular-nums}
#matched td,#matched th{padding:5px 3px;border-bottom:1px solid #31434a}
#matched tr[aria-selected=true]{outline:2px solid #f6c261;outline-offset:-1px}
#matched td:nth-child(4n+2){border-left:2px solid #233c43}
#matched button{padding:2px 7px;font-size:13px}
#matched h2{margin:8px 0}#matched p{margin:8px 0}#matched{overflow:auto}
#matched small{color:#b4d9dd}#matched table{min-width:495px}
</style>
<section id="matched"><h2>V9　同帧对照</h2><p id="joint9"></p>
<p>下表每个分数表示 9 组参数中通过两个时窗的组数。逐行选择 B53 管壁高度，右图的橙圈随之移动。橙圈只标示试探位置，不计入正式图。最右列显示各段共同有效的邻帧数和较早帧数。</p>
<table><thead><tr><th>高度 y</th><th colspan="4">靠近 B70</th><th colspan="4">中段</th><th colspan="4">贴近 B53</th><th>有效帧</th></tr>
<tr><th>像素</th><th>V6</th><th>DIS</th><th>FB</th><th>NCC</th><th>V6</th><th>DIS</th><th>FB</th><th>NCC</th><th>V6</th><th>DIS</th><th>FB</th><th>NCC</th><th>近 / 早</th></tr></thead><tbody id="scan9"></tbody></table>
<p id="picked9"></p>
<small>FB 为 Farneback 光流，NCC 为局部归一化互相关。每一段只比较四种方法共同有效的帧，少于 3 帧时显示缺测。四种方法共享 V8 的管壁估计。不同高度和分段的有效帧可能不同。分数反映采样稳定性，不能解释为连接概率。</small></section>
<script>
const M9=__MATCHED_DATA__
const fmt9=v=>v[1].map(n=>n+'/'+v[0]).join('、')
$('joint9').textContent='B54 接缝两端同时呈正对比的帧数，按 V6、DIS、FB、NCC 排列，邻窗分别为 '+fmt9(M9.pairs.near)+'，较早时窗为 '+fmt9(M9.pairs.earlier)+'。本轮保留 V8 正式图，B54 与 B70 的接点都未确认。'
function selected9(row,el){
  k=70;v=true;$('on').checked=true;draw()
  for(const tr of $('scan9').children)tr.setAttribute('aria-selected',String(tr===el))
  let [x,y]=row[0]
  $('right').insertAdjacentHTML('beforeend','<circle cx="'+x+'" cy="'+y+'" r=".56" stroke="#ff8957" fill="none" stroke-width=".16"/>')
  $('picked9').textContent='选中试探点 ('+x+', '+y+')。从 B70 侧到管壁，四种配准中最低的通过组数依次为 '+row[1].map(a=>a.includes(null)?'缺测':Math.min(...a)+'/9').join('、')+'。'
  $('nav').scrollIntoView({block:'start'})
}
for(const row of M9.rows){
  let tr=document.createElement('tr'),td=tr.insertCell(),b=document.createElement('button')
  b.textContent=row[0][1].toFixed(1);b.onclick=()=>selected9(row,tr);td.append(b)
  for(let n of row[1].flat()){
    let cell=tr.insertCell();cell.textContent=n===null?'—':n
    if(n!==null)cell.style.backgroundColor='rgba(24,163,135,'+(.06+.063*n)+')'
    if(n>=7)cell.style.color='white'
  }
  tr.insertCell().textContent=row[2].map(a=>a.join('/')).join(' · ')
  $('scan9').append(tr)
}
for(const el of [$('nav'),$('old'),$('now'),$('on'),$('candidate')])el.addEventListener('click',()=>{
 for(const tr of $('scan9').children)tr.removeAttribute('aria-selected')
 $('picked9').textContent=''
})
</script>"""
    return (base.replace('V8　/　第 52 帧','V9 复核　/　第 52 帧')
            .replace('DSA · 分支连接复核','DSA · 分支连接复核 <a href="#matched" style="color:#6ce2cd;font-size:14px">四种配准对照 ↓</a>')
            .replace('</html>',extra.replace('__MATCHED_DATA__',json.dumps(data,separators=(',',':'),allow_nan=False))+'</html>'))


if __name__ == '__main__':
    p = Path('outputs_v8')
    base = (p/'DSA_V8_接点复核.html').read_text(encoding='utf-8')
    d = json.loads(Path(sys.argv[1]).read_text())
    html = render(base, compact(d))
    with (p/'DSA_V9_接点复核.html').open('x',encoding='utf-8') as f:
        f.write(html)
