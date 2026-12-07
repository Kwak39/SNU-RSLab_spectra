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
  let editable=false, roles=[], edits=new Map(), editors=[], editorNodes=new Map(), composing=new Set();
  let footer=null, editCount=null, applyButton=null, lastCommit=null, baseHeight=285;
  function send(type, fields) {
    root.parent.postMessage(Object.assign({isStreamlitMessage:true,type},fields || {}),'*');
  }
  function frameHeight(height) {
    if (lastHeight !== height) {lastHeight=height; send('streamlit:setFrameHeight',{height});}
  }
  function syncEdits() {
    editors.forEach(editor => {editor.disabled=disabled;});
    if (footer) footer.hidden=!editable;
    if (editCount) editCount.textContent=edits.size ? `미적용 ${edits.size}행 · 여러 Label을 입력한 뒤 한 번에 적용하세요.` : '표에서 Label·배정을 직접 수정할 수 있습니다.';
    if (applyButton) applyButton.disabled=disabled || edits.size===0 || composing.size>0;
    frameHeight(baseHeight+(editable?Math.max(74,(footer && footer.scrollHeight) || 0):0));
  }
  function setDraft(index,field,value) {
    const initial=String(rows[index][field] == null ? '' : rows[index][field]);
    const change=Object.assign({},edits.get(index) || {});
    if (value===initial && !(field==='label' && initial==='여러 label')) delete change[field]; else change[field]=value;
    if (Object.keys(change).length) edits.set(index,change); else edits.delete(index);
    syncEdits();
  }
  function ensureFooter() {
    if (footer || !editable) return;
    footer=document.createElement('div'); footer.className='editor-footer';
    const copy=document.createElement('div');
    editCount=document.createElement('div'); editCount.className='edit-count';
    const note=cell('div','페이지·필터 변경이나 아래 일괄 배정 전에 적용하세요.'); note.className='edit-note';
    copy.appendChild(editCount); copy.appendChild(note);
    applyButton=cell('button','표 변경사항 한 번에 적용'); applyButton.type='button';
    applyButton.addEventListener('click',() => {
      if (disabled || !edits.size || composing.size) return;
      const changes=[...edits.entries()].sort((a,b)=>a[0]-b[0]).map(([row,change])=>Object.assign({row},change));
      const nonce=revision+1;
      lastCommit={identity,nonce,changes}; emit();
    });
    footer.appendChild(copy); footer.appendChild(applyButton); document.body.appendChild(footer);
  }
  function fieldEditor(index,name,record) {
    const initial=String(record[name] == null ? '' : record[name]);
    const input=document.createElement(name==='set' ? 'select' : 'input');
    input.className='cell-editor'; input.setAttribute('aria-label',`${index+1}행 ${name==='set'?'배정':'물질명'}`);
    input.setAttribute('spellcheck','false'); input.spellcheck=false;
    input.setAttribute('autocorrect','off'); input.setAttribute('autocapitalize','off'); input.setAttribute('autocomplete','off');
    if (name==='set') {
      if (!roles.includes(initial)) {
        const option=cell('option',initial ? `${initial} · 유지` : '미지정'); option.value=''; option.disabled=true; input.appendChild(option);
      }
      roles.forEach(value=>{const option=cell('option',value); option.value=value; input.appendChild(option);});
    } else input.type='text';
    input.value=name==='set' && !roles.includes(initial) ? '' : name==='label' && initial==='여러 label' ? '' : initial;
    if (name==='label' && initial==='여러 label') input.setAttribute('placeholder','여러 Label · 입력하면 전체 변경');
    ['click','mousedown','keydown'].forEach(type=>input.addEventListener(type,event=>event.stopPropagation()));
    input.addEventListener(name==='set'?'change':'input',()=>setDraft(index,name,input.value));
    input.addEventListener('compositionstart',()=>{composing.add(input);syncEdits();});
    input.addEventListener('compositionend',()=>{composing.delete(input);setDraft(index,name,input.value);});
    const byField=editorNodes.get(index) || {}; byField[name]=input; editorNodes.set(index,byField);
    editors.push(input); return input;
  }
  function acknowledge(nonce) {
    if (!lastCommit || !Number.isSafeInteger(nonce) || nonce!==lastCommit.nonce) return;
    lastCommit.changes.forEach(submitted => {
      const change=Object.assign({},edits.get(submitted.row) || {});
      ['label','set'].forEach(field => {
        if (!(field in submitted)) return;
        // A later keystroke wins over an older server acknowledgement.
        if (field in change && change[field]!==submitted[field]) return;
        const editor=(editorNodes.get(submitted.row) || {})[field];
        if (editor && composing.has(editor)) return;
        delete change[field];
        if (editor) {
          const actual=String((rows[submitted.row] || {})[field] || '');
          editor.value=field==='set' && !roles.includes(actual) ? '' : field==='label' && actual==='여러 label' ? '' : actual;
        }
      });
      if (Object.keys(change).length) edits.set(submitted.row,change); else edits.delete(submitted.row);
    });
    lastCommit=null;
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
    const value={identity,rows:selected.slice(),revision,anchor};
    if (lastCommit) value.edit_commit=lastCommit;
    send('streamlit:setComponentValue',{value,dataType:'json'});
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
    // Same-origin component: reuse the app's bundled Korean font stylesheet.
    // Text/selection/edit events stay independent of font loading.
    try {
      const source=root.parent.document.getElementById('rslab-font-style');
      if (source && !document.getElementById('rslab-font-style')) {
        const fontStyle=source.cloneNode(true);
        fontStyle.textContent=source.textContent.replace(/url\("([^"\n]+)"\)/g,
          (_,url) => 'url("'+new URL(url,root.parent.document.baseURI).href+'")');
        document.head.appendChild(fontStyle);
      }
    } catch (error) { /* Host policies may isolate the component document. */ }
    const theme=data.theme || {};
    [['--background',theme.backgroundColor],['--secondary',theme.secondaryBackgroundColor],
      ['--text',theme.textColor],['--accent',theme.primaryColor]].forEach(([key,value]) => {
      if (typeof value==='string') document.documentElement.style.setProperty(key,value);
    });
    if (theme.base) document.documentElement.style.colorScheme=theme.base==='dark' ? 'dark' : 'light';
    if (!samePage) {selected=cleanRows(args.selected_rows,nextRows.length); anchor=Number.isInteger(args.anchor_row) && args.anchor_row>=0 && args.anchor_row<nextRows.length ? args.anchor_row : null; revision=incoming;}
    else if (incoming>=revision) {selected=cleanRows(args.selected_rows,nextRows.length); revision=incoming;}
    // An older server rerender must not undo a more recent optimistic click.
    identity=nextIdentity; rows=nextRows; disabled=Boolean(data.disabled);
    editable=Boolean(args.editable); roles=Array.isArray(args.role_options) ? args.role_options : [];
    if (!samePage) {edits=new Map();editors=[];editorNodes=new Map();composing.clear();lastCommit=null;}
    else acknowledge(args.acknowledged_nonce);
    ensureFooter(); syncEdits();
    const height=Math.max(76,Math.min(Number(args.height)||285,600)); baseHeight=height;
    grid.style.height=(height-2)+'px'; frameHeight(height+(editable?Math.max(74,(footer && footer.scrollHeight)||0):0));
    if (samePage) {syncSelection();return;} // Preserve draft inputs, focus and IME composition.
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
        const element=cell('td',editable && ['label','set'].includes(name) ? '' : (record || {})[name]);
        if (editable && ['label','set'].includes(name)) element.appendChild(fieldEditor(index,name,record || {}));
        if (name==='file') {element.className='file-cell'; element.title=String((record || {})[name] || '');}
        row.appendChild(element);
      });
      row.addEventListener('mousedown',event => {if (event.shiftKey) event.preventDefault();});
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
    syncSelection(); syncEdits(); grid.scrollTop=scroll;
    if (focusedRow>=0 && rowNodes[focusedRow]) rowNodes[focusedRow].focus({preventScroll:true});
    // Rendering is deliberately read-only: emitting here would cause rerun loops.
  }
  root.addEventListener('message',event => {
    if (event.source===root.parent && event.data && event.data.type==='streamlit:render') render(event.data);
  });
  send('streamlit:componentReady',{apiVersion:1});
})(typeof window !== 'undefined' ? window : globalThis);
