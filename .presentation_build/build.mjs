import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile, FileBlob } from '@oai/artifact-tool';

const root = '/Users/stanislavmalarcuk/Desktop/диплом';
const build = path.join(root, '.presentation_build');
const output = path.join(root, 'output/presentation');
const skill = '/Users/stanislavmalarcuk/.codex/plugins/cache/openai-primary-runtime/presentations/26.923.10815/skills/presentations';
const python = '/Users/stanislavmalarcuk/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const { finalizePresentation } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')));
await fs.mkdir(output, { recursive: true });

const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
function text(slide, name, value, x, y, w, h, size=25, options={}) {
  const sh = slide.shapes.add({ name, geometry: 'textbox', position: {left:x,top:y,width:w,height:h}, fill:'none', line:{fill:'none',width:0} });
  sh.text = value;
  sh.text.style = { typeface:'Arial', fontSize:size, color:'#191919', autoFit:'none', wrap:'none',
    insets:{top:0,left:0,right:0,bottom:0}, verticalAlignment:'top', ...options };
  return sh;
}
function slide(title) {
  const s=p.slides.add();
  s.background.fill='#F7F6F3';
  text(s,'slide-heading',title,42,18,1196,58,44,{bold:true,typeface:'Arial Narrow'});
  s.shapes.add({name:'reference-header-rule',geometry:'line',position:{left:0,top:84,width:1280,height:0},fill:'none',line:{fill:'#191919',width:1.4}});
  return s;
}

const s1=slide('ТЕМА');
text(s1,'thesis-title',
  'Разработка и исследование метода уменьшения\nразмерности текстовых эмбеддингов на основе\nобучаемого спектрального преобразования',
  68,145,1144,180,36,{alignment:'center'});
text(s1,'student-label','Выполняет',575,424,630,29,22,{bold:true});
text(s1,'student','Малярчук Станислав Янисович\nСтудент 4 курса ИИР НГУ, группа 23931',575,460,635,64,24);
text(s1,'supervisor-label','Научный руководитель',575,550,630,29,22,{bold:true});
text(s1,'supervisor','Гузанов Владимир Владимирович, доцент',575,586,660,36,24);
s1.speakerNotes.textFrame.setText('Работа посвящена постобработке эмбеддингов для семантического поиска. В исходной постановке готовый текстовый энкодер заморожен. PCA уменьшает размерность, затем небольшой обучаемый модуль меняет веса сохранённых компонент. Цель исследования состоит в проверке полезности этого обучения, а не в заранее гарантированном улучшении. ФИО и должность взяты из исходной презентации пользователя.');

const s2=slide('АКТУАЛЬНОСТЬ РАБОТЫ');
text(s2,'retrieval-context','Семантический поиск сопоставляет запросы и документы по их эмбеддингам.',52,112,1176,40,25);
text(s2,'cost-heading','Большие векторы увеличивают затраты памяти',52,174,1176,34,26,{bold:true});
text(s2,'memory-example','1 млн векторов float32: 768 координат занимают 3,07 ГБ, 128 координат занимают 0,51 ГБ.\nСокращение размерности в 6 раз уменьшает объём самих векторов в 6 раз.',52,217,1176,76,24);
text(s2,'limits-heading','Статистические критерии не гарантируют качество поиска',52,310,1176,34,26,{bold:true});
text(s2,'limits','PCA сохраняет направления с наибольшей дисперсией, whitening выравнивает их масштабы.\nОба метода напрямую не оптимизируют релевантность документов запросу. [1, 2]',52,353,1176,75,24);
text(s2,'question-heading','Исследовательский вопрос',52,449,1176,34,26,{bold:true});
text(s2,'question','Можно ли обучением весов PCA-компонент повысить качество поиска при той же\nразмерности, не дообучая текстовый энкодер?',52,492,1176,78,25);
text(s2,'memory-caveat','Расчёт памяти: N × d × 4 байта. ГБ = 10⁹ байт. Без текстов, поискового индекса и рабочих массивов.',52,603,1176,27,16,{color:'#505050'});
text(s2,'reference-one','[1] Su et al. Whitening Sentence Representations for Better Semantics and Faster Retrieval. 2021. arXiv:2103.15316.',52,641,1176,23,15,{color:'#505050'});
text(s2,'reference-two','[2] Li et al. Spectral Tempering for Embedding Compression in Dense Passage Retrieval. SIGIR 2026. arXiv:2603.19339.',52,669,1176,23,15,{color:'#505050'});
s2.speakerNotes.textFrame.setText('Актуальность связана с компромиссом между размером векторов и качеством поиска. Расчёт является иллюстрацией, а не экспериментальным результатом: 1 000 000 × 768 × 4 = 3 072 000 000 байт, 1 000 000 × 128 × 4 = 512 000 000 байт. Отношение равно 6. Это не означает шестикратного ускорения всей системы. PCA максимизирует сохранённую дисперсию, а не метрику релевантности. Whitening до нормализации выравнивает ковариацию при стандартных условиях и может усиливать шум. Есть близкие спектральные методы, поэтому не заявляем отсутствие аналогов. Проверяем, дают ли отдельные обучаемые веса преимущество перед сильными фиксированными или настроенными спектральными преобразованиями.\nИсточники: https://arxiv.org/abs/2103.15316 ; https://arxiv.org/abs/2603.19339 .');

const s3=slide('ЦЕЛЬ И ЗАДАЧИ');
text(s3,'goal-label','Цель',52,114,1160,35,28,{bold:true});
text(s3,'goal','Разработать метод сжатия текстовых эмбеддингов с обучаемыми весами\nPCA-компонент и оценить его эффективность по качеству семантического\nпоиска и затратам памяти.',52,155,1176,102,27);
text(s3,'tasks-label','Задачи',52,282,1176,35,28,{bold:true});
const tasks=[
  'Проанализировать PCA, whitening и современные методы спектрального сжатия.',
  'Разработать регуляризованное преобразование с фиксированным PCA-базисом\nи обучаемыми весами компонент.',
  'Подготовить данные NFCorpus и FiQA, реализовать алгоритм и обучить веса\nна разметке релевантности запросов и документов.',
  'Сравнить с PCA, настроенным частичным whitening и SpecTemp при одинаковой\nразмерности по nDCG@10, Recall@10, памяти и времени поиска.',
  'Исследовать влияние размерности, объёма обучения и регуляризации,\nопределить условия применимости и ограничения метода.'
];
const ys=[331,379,454,529,604];
tasks.forEach((t,i)=>{
  text(s3,`task-number-${i+1}`,`${i+1}.`,52,ys[i],35,35,24,{bold:true});
  text(s3,`task-${i+1}`,t,96,ys[i],1130,70,24);
});
s3.speakerNotes.textFrame.setText('План исследования, а не отчёт о завершённых экспериментах. Исходный метод: вычислить эмбеддинги замороженным энкодером, оценить PCA на разрешённых обучающих документах, сохранить k главных компонент, инициализировать веса частичным whitening, обучить регуляризованные поправки по контрастивной функции потерь. Энкодер и PCA-базис фиксированы. Лучший вариант выбирается по валидации, итоговое сравнение проводится на тесте при одинаковой размерности и одинаковом типе хранения. Для реальных датасетов нужно учитывать все известные релевантные документы. Сравниваем также с исходными несжатыми векторами. В прототипе пока реализован только эксперимент на синтетических данных. Влияние регуляризации и объёма обучения исследуем на валидации без подбора по тесту. Источники данных: https://huggingface.co/datasets/BeIR/nfcorpus ; https://huggingface.co/datasets/BeIR/fiqa . Близкий метод: https://arxiv.org/abs/2603.19339 .');

const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
const finalPath=path.join(output,'23931_Malyarchuk_SY_revised.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath,
  explicitTotalSlideCount:3,pythonExecutable:python,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],
  fontPolicy:{basis:'design',families:['Arial','Arial Narrow']},
  verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
console.log(JSON.stringify(result));
const final=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<final.slides.items.length;i++){
  const image=await final.export({slide:final.slides.items[i],format:'png',scale:1.25});
  await fs.writeFile(path.join(build,`final-${i+1}.png`),new Uint8Array(await image.arrayBuffer()));
}
