import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { motion } from 'motion/react'
import { PageHeader } from '../components/ui'
import { CLASS_META } from '../utils/constants'

const SECTIONS = [
  ['question', 'Research question'],
  ['gap', 'Research gap'],
  ['objectives', 'Objectives'],
  ['dataset', 'Dataset'],
  ['method', 'Methodology'],
  ['design', 'Experimental design'],
  ['metrics', 'Evaluation metrics'],
  ['limitations', 'Limitations'],
  ['integration', 'Platform & data integrity'],
  ['references', 'References'],
]

export default function Methodology() {
  const [active, setActive] = useState(SECTIONS[0][0])
  const { hash } = useLocation()

  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView({ behavior: 'smooth' })
  }, [hash])

  useEffect(() => {
    const obs = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setActive(e.target.id)),
      { rootMargin: '-90px 0px -65% 0px' },
    )
    SECTIONS.forEach(([id]) => { const el = document.getElementById(id); if (el) obs.observe(el) })
    return () => obs.disconnect()
  }, [])

  return (
    <>
      <PageHeader index="07" eyebrow="Research & methodology" title="Research & Methodology" lead="The research question, design and limitations behind every result on this platform." />
      <div className="container section">
        <div className="doc">
          <nav className="toc" aria-label="On this page">
            <ol>
              {SECTIONS.map(([id, label]) => (
                <li key={id}><a href={`#${id}`} className={active === id ? 'active' : ''} onClick={(e) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' }); history.replaceState(null, '', `#${id}`) }}>{active === id && <motion.span layoutId="toc-pill" className="toc-pill" transition={{ type: 'spring', stiffness: 420, damping: 34 }} />}{label}</a></li>
              ))}
            </ol>
          </nav>
          <article className="prose">
            <section id="question">
              <h2>Research question</h2>
              <blockquote>How well do deep-learning road damage detectors generalise to countries not seen during training, particularly for small defects, and does scale-aware image processing improve their performance?</blockquote>
              <p>This decomposes into three sub-questions:</p>
              <ul>
                <li><b>RQ1, cross-regional generalisation:</b> how large is the performance drop from training countries to unseen countries?</li>
                <li><b>RQ2, small-object detection:</b> are small defects disproportionately missed, and is this worse on unseen countries?</li>
                <li><b>RQ3, scale-aware processing:</b> do contrast enhancement and tiled inference improve small-defect recall, and at what cost in precision and speed?</li>
              </ul>
            </section>

            <section id="gap">
              <h2>Research gap</h2>
              <p>Road damage detection benchmarks typically report a single aggregate score over a pooled test set. Such a score can hide two practically important weaknesses:</p>
              <ol>
                <li><b>Regional transfer.</b> Road agencies want to deploy models in places where little labelled data exists. Pooled scores do not show how a model behaves on roads from a country it was not trained on.</li>
                <li><b>Defect scale.</b> Early-stage, small cracks are the cheapest to repair but the hardest to detect. Aggregate mAP is dominated by larger, more numerous objects.</li>
              </ol>
              <p>This project performs a per-country, size-stratified analysis with an explicit train/unseen split, and pairs it with qualitative failure analysis. <em>(The team should support this gap statement with its literature review before submission.)</em></p>
            </section>

            <section id="objectives">
              <h2>Objectives</h2>
              <ol>
                <li>Prepare per-country, reproducible splits of RDD2022 in YOLO format.</li>
                <li>Train a baseline YOLO detector on a subset of countries.</li>
                <li>Evaluate on held-out data from every country, separating training and unseen countries.</li>
                <li>Stratify recall by object size (small / medium / large) and by damage class.</li>
                <li>Implement and evaluate scale-aware processing: CLAHE contrast enhancement, sharpening and tiled (sliced) inference.</li>
                <li>Collect, categorise and explain systematic failure cases.</li>
              </ol>
            </section>

            <section id="dataset">
              <h2>Dataset</h2>
              <p><b>RDD2022</b> (Arya et al., 2022) contains 47,420 road images from India, Japan, the Czech Republic, Norway, the United States and China, with more than 55,000 annotated instances of road damage in Pascal-VOC format. Images were captured with different devices and mounting configurations in each country, which is the source of the domain shift studied here.</p>
              <p>We use the four benchmark damage classes:</p>
              <ul>
                {Object.entries(CLASS_META).map(([code, m]) => <li key={code}><code>{code}</code>: {m.label}</li>)}
              </ul>
              <p>Only the training portion of RDD2022 has public labels, so we create a seeded 80/20 train/validation split <em>within each country</em> (<code>scripts/prepare_rdd2022.py</code>). Exact per-country counts are computed from the data by <code>scripts/dataset_stats.py</code> and appear on the Cross-Country and Small Damage pages once generated.</p>
            </section>

            <section id="method">
              <h2>Methodology</h2>
              <h3>Detection model</h3>
              <p>We fine-tune a COCO-pretrained Ultralytics YOLO model (PyTorch) on the training countries. YOLO is a single-stage detector that predicts boxes and class probabilities in one pass (Redmon et al., 2016), making it suitable for real-time inspection.</p>
              <h3>Scale-aware image processing</h3>
              <ul>
                <li><b>CLAHE</b> (Zuiderveld, 1994) on the luminance channel raises local contrast so thin cracks stand out from asphalt texture.</li>
                <li><b>Unsharp masking</b> emphasises fine edges.</li>
                <li><b>Tiled (sliced) inference</b> (cf. SAHI, Akyon et al., 2022): the full-resolution image is split into overlapping 640 px tiles, each tile is processed separately, and results are merged with class-wise non-maximum suppression. A full-frame pass is also kept so large defects spanning tiles are not lost.</li>
              </ul>
              <h3>Failure analysis</h3>
              <p>Images with false positives or false negatives at the operating threshold are exported by the evaluation script and reviewed by the team, who assign a cause (e.g. shadow, road marking, small object, low light) and a possible explanation.</p>
            </section>

            <section id="design">
              <h2>Experimental design</h2>
              <ul>
                <li><b>Protocol:</b> leave-countries-out. Train on a subset of countries (default: Japan, India, Czech Republic); evaluate on every country's validation split.</li>
                <li><b>Controlled variables:</b> architecture, training schedule, seed and confidence threshold are fixed when comparing processing techniques.</li>
                <li><b>Independent variables:</b> preprocessing (none / CLAHE), input resolution (640 / 1024), inference mode (full image / tiled).</li>
                <li><b>Dependent variables:</b> precision, recall, mAP@0.5, small-object recall, inference time.</li>
                <li><b>Ablation:</b> each technique is evaluated alone and combined (see the Experiment Playground).</li>
              </ul>
            </section>

            <section id="metrics">
              <h2>Evaluation metrics</h2>
              <p>A prediction is a true positive when it has the same class as an unmatched ground-truth box and IoU ≥ 0.5. Predictions are matched greedily in order of confidence. The same rule is implemented in <code>backend/cv/metrics.py</code> and in the browser for live highlighting.</p>
              <ul>
                <li><b>Precision</b> = TP / (TP + FP); <b>Recall</b> = TP / (TP + FN), at the operating confidence threshold.</li>
                <li><b>mAP@0.5</b>: mean over classes of the area under the all-point-interpolated precision-recall curve.</li>
                <li><b>Size buckets</b> follow MS-COCO (Lin et al., 2014): small &lt; 32² px, medium 32²–96² px, large ≥ 96² px, measured on the original image. Because image resolution differs by country, a relative-area mode is also available.</li>
                <li><b>Generalisation gap</b> = mean metric on training countries − mean metric on unseen countries.</li>
              </ul>
            </section>

            <section id="limitations">
              <h2>Limitations</h2>
              <ul>
                <li><b>Dataset ≠ reality.</b> RDD2022 samples particular routes and devices; dataset statistics do not represent national road conditions, and country scores reflect model transfer, not infrastructure quality.</li>
                <li><b>Confounded domain shift.</b> Country differences are entangled with camera type, resolution and viewpoint (e.g. motorbike vs. drone imagery in China), so a drop cannot be attributed to geography alone.</li>
                <li><b>Label noise and class ambiguity.</b> Annotation conventions vary; alligator vs. longitudinal cracking is often ambiguous.</li>
                <li><b>Validation split.</b> Test labels are not public, so results use a held-out portion of the training data.</li>
                <li><b>Size thresholds.</b> Absolute pixel thresholds interact with image resolution; conclusions should be checked with relative thresholds.</li>
                <li><b>Compute.</b> Undergraduate GPU budgets limit model size and the number of repeated runs; variance across seeds should be reported where possible.</li>
              </ul>
            </section>

            <section id="integration">
              <h2>Platform & data integrity</h2>
              <p>Every chart and table carries a source badge:</p>
              <ul>
                <li><b>Demonstration data</b>: hand-authored values or synthetic images used to demonstrate the interface. These are not findings.</li>
                <li><b>Experimental result</b>: written by <code>scripts/evaluate.py</code> into <code>backend/data/results/</code>.</li>
                <li><b>Computed from RDD2022</b>: dataset statistics from <code>scripts/dataset_stats.py</code>.</li>
              </ul>
              <p>When no trained weights are present the Detection Lab never invents predictions for uploaded images. To connect a model, place weights at <code>backend/weights/baseline.pt</code> (and optionally <code>improved.pt</code>), install <code>requirements-ml.txt</code> and restart the API. See <code>docs/INTEGRATION.md</code> for the full workflow.</p>
            </section>

            <section id="references">
              <h2>References</h2>
              <ol className="refs">
                <li>Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., &amp; Sekimoto, Y. (2022). RDD2022: A multi-national image dataset for automatic road damage detection. <em>arXiv:2209.08538</em>.</li>
                <li>Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Mraz, A., Kashiyama, T., &amp; Sekimoto, Y. (2021). Deep learning-based road damage detection and classification for multiple countries. <em>Automation in Construction, 132</em>, 103935.</li>
                <li>Maeda, H., Sekimoto, Y., Seto, T., Kashiyama, T., &amp; Omata, H. (2018). Road damage detection and classification using deep neural networks with smartphone images. <em>Computer-Aided Civil and Infrastructure Engineering, 33</em>(12), 1127–1141.</li>
                <li>Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common objects in context. <em>ECCV</em>.</li>
                <li>Akyon, F. C., Altinuc, S. O., &amp; Temizel, A. (2022). Slicing aided hyper inference and fine-tuning for small object detection. <em>IEEE ICIP</em>.</li>
                <li>Redmon, J., Divvala, S., Girshick, R., &amp; Farhadi, A. (2016). You only look once: Unified, real-time object detection. <em>CVPR</em>.</li>
                <li>Jocher, G., Chaurasia, A., &amp; Qiu, J. (2023). <em>Ultralytics YOLOv8</em> [Software]. https://github.com/ultralytics/ultralytics</li>
                <li>Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In <em>Graphics Gems IV</em> (pp. 474–485). Academic Press.</li>
              </ol>
              <p className="small muted">Check the citation details against the original sources and your required referencing style before submission.</p>
            </section>
          </article>
        </div>
      </div>
    </>
  )
}
