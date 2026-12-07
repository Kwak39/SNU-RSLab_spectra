(function (root) {
  'use strict';
  function cleanRows(values, count) {
    return [...new Set((Array.isArray(values) ? values : []).filter(i => Number.isInteger(i) && i >= 0 && i < count))].sort((a,b) => a-b);
  }
  function nextSelection(values, anchor, index, shift, count) {
    const selected = new Set(cleanRows(values, count));
    if (!Number.isInteger(index) || index < 0 || index >= count) return {rows:[...selected], anchor};
    if (shift && Number.isInteger(anchor) && anchor >= 0 && anchor < count) {
      for (let i=Math.min(anchor,index); i<=Math.max(anchor,index); i++) selected.add(i);
    } else {
      if (selected.has(index)) selected.delete(index); else selected.add(index);
      anchor = index;
    }
    return {rows:[...selected].sort((a,b) => a-b), anchor};
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {cleanRows,nextSelection};
  if (!root.document) return;

  const document = root.document;
  const grid = document.getElementById('grid');
  const head = document.querySelector('thead');
  const body = document.querySelector('tbody');
  let identity = null, rows = [], selected = [], anchor = null, revision = 0, disabled = false;
  let headerCheck = null, rowNodes = [], inputs = [], lastHeight = null;
  function send(type, fields) {
    root.parent.postMessage(Object.assign({isStreamlitMessage:true,type},fields || {}),'*');
  }
  function frameHeight(height) {
    if (lastHeight !== height) {lastHeight=height; send('streamlit:setFrameHeight',{height});}
  }
  function syncSelection() {
    const current = new Set(selected);
    inputs.forEach((input,i) => {input.checked=current.has(i); input.disabled=disabled;});
    rowNodes.forEach((row,i) => row.setAttribute('aria-selected',String(current.has(i))));
    if (headerCheck) {
      headerCheck.checked=rows.length>0 && selected.length===rows.length;
      headerCheck.indeterminate=selected.length>0 && selected.length<rows.length;
      headerCheck.disabled=disabled || !rows.length;
    }
  }
  function emit() {
    revision++;
    syncSelection();
    send('streamlit:setComponentValue',{value:{identity,rows:selected.slice(),revision},dataType:'json'});
  }
  function activate(index,event) {
    if (disabled) return;
    const next=nextSelection(selected,anchor,index,event.shiftKey,rows.length);
    selected=next.rows; anchor=next.anchor; emit();
  }
  function cell(tag,text) {
    const element=document.createElement(tag); element.textContent=String(text == null ? '' : text); return element;
  }
  function render(data) {
    const args=data.args || {};
    const nextRows=Array.isArray(args.rows) ? args.rows : [];
    const columns=Array.isArray(args.columns) ? args.columns : [];
    const incoming=Number.isSafeInteger(args.revision) ? args.revision : 0;
    const samePage=identity===args.identity;
    const focusedRow=samePage && document.hasFocus() ? rowNodes.indexOf(document.activeElement) : -1;
    const nextIdentity=typeof args.identity==='string' ? args.identity : '';
    const theme=data.theme || {};
    [['--background',theme.backgroundColor],['--secondary',theme.secondaryBackgroundColor],
      ['--text',theme.textColor],['--accent',theme.primaryColor]].forEach(([key,value]) => {
      if (typeof value==='string') document.documentElement.style.setProperty(key,value);
    });
    if (theme.base) document.documentElement.style.colorScheme=theme.base==='dark' ? 'dark' : 'light';
    if (!samePage) {selected=cleanRows(args.selected_rows,nextRows.length); anchor=null; revision=incoming;}
    else if (incoming>=revision) {selected=cleanRows(args.selected_rows,nextRows.length); revision=incoming;}
    // An older server rerender must not undo a more recent optimistic click.
    identity=nextIdentity; rows=nextRows; disabled=Boolean(data.disabled);
    const height=Math.max(76,Math.min(Number(args.height)||285,600));
    grid.style.height=(height-2)+'px'; frameHeight(height);
    const scroll=grid.scrollTop;
    head.replaceChildren(); body.replaceChildren(); rowNodes=[]; inputs=[];
    const header=document.createElement('tr');
    const selectHeader=document.createElement('th');
    headerCheck=document.createElement('input'); headerCheck.type='checkbox'; headerCheck.setAttribute('aria-label','현재 페이지 전체 선택');
    headerCheck.addEventListener('click',() => {if (!disabled) {selected=headerCheck.checked ? rows.map((_,i)=>i) : []; anchor=null; emit();}});
    selectHeader.appendChild(headerCheck); header.appendChild(selectHeader);
    columns.forEach(name => header.appendChild(cell('th',(args.column_labels || {})[name] || name)));
    head.appendChild(header);
    rows.forEach((record,index) => {
      const row=document.createElement('tr'); row.tabIndex=0;
      const selectCell=document.createElement('td');
      const input=document.createElement('input'); input.type='checkbox'; input.tabIndex=-1;
      input.setAttribute('aria-label',String((record || {}).file || ('Spectrum '+(index+1)))+' 선택');
      input.addEventListener('click',event => {event.stopPropagation(); activate(index,event);});
      selectCell.appendChild(input); row.appendChild(selectCell); inputs.push(input);
      columns.forEach(name => {
        const element=cell('td',(record || {})[name]);
        if (name==='file') {element.className='file-cell'; element.title=String((record || {})[name] || '');}
        row.appendChild(element);
      });
      row.addEventListener('click',event => activate(index,event));
      row.addEventListener('keydown',event => {
        if (event.key===' ' || event.key==='Enter') {event.preventDefault();activate(index,event);}
        else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase()==='a') {
          event.preventDefault(); if (!disabled) {selected=rows.map((_,i)=>i);anchor=null;emit();}
        } else if (['ArrowDown','ArrowUp','Home','End'].includes(event.key)) {
          event.preventDefault();
          const target=event.key==='Home' ? 0 : event.key==='End' ? rows.length-1 : Math.max(0,Math.min(rows.length-1,index+(event.key==='ArrowDown'?1:-1)));
          rowNodes[target].focus();
          if (event.shiftKey) activate(target,event);
        }
      });
      body.appendChild(row); rowNodes.push(row);
    });
    if (!rows.length) {
      const row=document.createElement('tr'); const empty=cell('td','표시할 데이터가 없습니다.');
      empty.colSpan=columns.length+1; empty.className='empty';row.appendChild(empty);body.appendChild(row);
    }
    syncSelection(); grid.scrollTop=scroll;
    if (focusedRow>=0 && rowNodes[focusedRow]) rowNodes[focusedRow].focus({preventScroll:true});
    // Rendering is deliberately read-only: emitting here would cause rerun loops.
  }
  root.addEventListener('message',event => {
    if (event.source===root.parent && event.data && event.data.type==='streamlit:render') render(event.data);
  });
  send('streamlit:componentReady',{apiVersion:1});
})(typeof window !== 'undefined' ? window : globalThis);
