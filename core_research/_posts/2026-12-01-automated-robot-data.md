---
layout: post
title: "An Agentic Real2Sim Framework Towards Unlimited Embodied VLM Data Production"
date: 2026-12-09
category: core_research
author: "Tong Guo"
description: "An agentic Real2Sim framework towards fully automated, zero-annotation embodied VLM data production through rigid-body grasp synthesis and execution verification."
mermaid: true
---

# An Agentic Real2Sim Framework Towards Unlimited Embodied VLM Data Production

### Abstract

Embodied vision-language models (VLMs) require data that connect visual observations and language instructions to spatially grounded actions. The dominant cost is not only image collection, but also the annotation of objects, contact points, three-dimensional coordinates, and action sequences. We propose an automated agentic Real2Sim framework that replaces per-sample geometric annotation with programmatic scene reconstruction, state-derived spatial supervision generation, and execution-based verification. The central innovation is **agentic orchestration of the data-collection loop**: once task specifications and safety constraints are provided, the system autonomously coordinates perception, reconstruction, spatial supervision generation, candidate execution, and dataset assembly without manual geometric labels or trajectory demonstrations. Given unlabeled real-world images, a code-generating large language model constructs or reuses a parametric three-dimensional simulation. Automatic visual correspondence and multi-view calibration align the simulated scene with the real observation, while a known object dimension establishes metric scale. Within this simulation, the LLM-driven agent generates geometric task programs that read rigid-body object state and compute two-finger contact positions, grasp centers, closing directions, and motion targets. Candidate grasps and plans are then executed in the physics simulator, which automatically verifies task success and rejects invalid trajectories. Every simulation-successful candidate intended for publication must then pass real-robot verification. A large multimodal language model (MLLM) serves as the success judge, replacing per-sample human accept/reject decisions: given the task instruction, predefined success criteria, and recorded execution evidence, it returns PASS, FAIL, or UNCERTAIN. Only candidates judged PASS are released as positive training data. The framework therefore follows the path **Real2D \\(\rightarrow\\) Sim3D \\(\rightarrow\\) spatial supervision labels \\(\rightarrow\\) verified data**, rather than asking humans to annotate the geometry of each image.

Our central observation is that reconstruction need not be photorealistic: it must preserve the geometry, poses, scale, and coordinate alignment required by the task. This task-centric relaxation enables object-by-object modeling, category-level code reuse, reusable scene assets, and inexpensive layout randomization. A proof-of-concept implementation based on MuJoCo reconstructs two tabletop settings, including a cluttered desktop and a multi-view scene containing an octopus-shaped massager and a green cube. The same repository also provides automatic demonstration collection and execution infrastructure for Lift, Stack, PickPlace, NutAssembly, Door, and Wipe. We define an evaluation protocol that separately measures reconstruction accuracy, the percentage of generated candidates receiving MLLM PASS verdicts after real-robot execution, MLLM verifier reliability, and the final real-robot success rate of the trained VLM. Quantitative real-robot results are reserved for ongoing experiments; all such entries in this manuscript are explicitly marked as **TBD** rather than estimated.

**Keywords:** embodied vision-language models, CodeLLM-based data generation, automatic data collection, zero human annotation, real-to-simulation, MuJoCo, robot learning, spatial supervision, geometric grasp synthesis, MLLM-based real-robot verification


### 1. Introduction

The performance of an embodied VLM depends on supervision that links what the robot sees to what it should do. For a tabletop manipulation task, a useful training example may contain an RGB image, a natural-language instruction, a sequence of action primitives, and spatial targets such as two-finger contact points or placement coordinates. Collecting the image is comparatively easy. Determining where the fingers should close, which point should be aligned with a receptacle, or which path a tool should follow is much more expensive. Repeating this process across objects, layouts, cameras, and tasks creates a fundamental data bottleneck.

Large robot datasets and generalist policies demonstrate the value of scaling robotic supervision \cite{ref3,ref4,ref5}. However, human teleoperation and manual spatial annotation are difficult to scale indefinitely. Simulation offers exact object states and inexpensive resets, but purely synthetic scenes can differ substantially from the physical environments in which a model must operate. Conversely, reconstructing every real scene at photorealistic quality introduces a second expensive pipeline and still does not guarantee that the resulting geometry is accurate enough for manipulation.

This paper explores a different division of labor. A code-generating LLM converts real images into an editable simulation; the simulator supplies geometric state; deterministic task programs convert that state into spatial supervision labels; and execution verifies whether those labels are useful. Human annotators are removed from the per-sample geometric-labeling loop. The goal is not to recover every visual detail, but to recover the actionable structure of the scene. A background cable, a partially visible peripheral object, or a visually complex surface can be omitted when it does not affect the target interaction. By contrast, object pose, gripper clearance, contact geometry, metric scale, and the transformation between simulated and robot coordinates must be preserved.

The approach is motivated by three practical observations. First, LLM-generated simulation code can turn a two-dimensional observation into a three-dimensional scene whose internal state directly provides spatial supervision labels. Second, complex scenes can be decomposed into individual objects and reusable object categories rather than reconstructed monolithically. Third, errors in automatically generated contact points need not be corrected by humans: multiple plausible candidates can be executed, and only physically successful candidates need be published as training data. Real-robot execution thus becomes a verifier of spatial supervision labels, not a source of manual labels.

We use **embodied VLM** to denote a vision-language model that receives images and instructions and emits a structured action plan. A separate controller performs coordinate conversion, inverse kinematics, and low-level execution. This setting is narrower than an end-to-end vision-language-action policy, but it isolates an important data problem: teaching the model to produce semantically correct and spatially grounded plans.

Rather than proposing another embodied VLM or another simulator, this work introduces an automated data-production layer for embodied VLMs, connecting unlabeled real observations, executable simulation, automatic spatial supervision generation, and execution-based verification in a single pipeline. Its key innovation is to make this layer **agentic**: the system autonomously chooses scene-construction or asset-reuse operations, generates and tests candidates, responds to verification outcomes, and assembles accepted samples. Simulation generation and filtering require no manually demonstrated trajectories or per-sample geometric labels. Every candidate released as a positive sample must then pass real-robot verification, with a large MLLM judging execution evidence against predefined task-success criteria instead of relying on per-sample human accept/reject decisions.

A second core idea is to use simulation as an **executable geometric reasoning space**, not merely a renderer. The LLM-driven agent generates programs that query rigid-body poses, dimensions, contact faces, and gripper constraints to synthesize opposing finger contacts and motion targets. These candidate grasps are executed and checked in physics simulation, so grasp supervision and its first verification signal are generated together without human demonstrations.

```mermaid
flowchart LR
    A["Real 2D images"] --> B["Agentic Real2Sim"]
    B --> C["Rigid-body grasp synthesis"]
    C --> D["Simulation verification"]
    D --> E["Real-robot verification<br/>large MLLM judge"]
    E --> F["Verified embodied VLM data"]
```

*Fig. 1. Conceptual overview of the framework. Real 2D images anchor agentic Real2Sim reconstruction; rigid-body geometry drives grasp synthesis and spatial supervision; simulation filters candidates before mandatory real-robot verification by a large MLLM. Only candidates judged PASS enter the verified training dataset.*

Our contributions are as follows:

1. **Agentic, automated, zero-annotation collection.** We connect unlabeled observations to verified dataset assembly through an agentic loop that coordinates reconstruction, deterministic spatial supervision generation, candidate execution, and acceptance. The framework eliminates manual contact-point, coordinate, and action-sequence annotation as well as manual trajectory collection; a large MLLM performs real-robot acceptance without per-sample human success judgments.
2. **Task-centric Real2Sim reconstruction.** We replace the requirement for complete photorealistic reconstruction with sufficient reconstruction for interaction, enabling selective modeling, object-level decomposition, and reusable procedural assets.
3. **Reusable multi-view calibration.** We separate reusable scene assets from view-dependent camera parameters and movable-object states. Joint calibration shares scene structure and camera intrinsics across views; subsequent images require only camera relocalization and, when necessary, updates to moved objects.
4. **LLM-driven geometric grasp synthesis and MLLM-based execution verification.** LLM-generated task programs read rigid-body geometry to compute two-finger contact positions, grasp centers, closing directions, and motion targets. Physics simulation executes candidate plans and advances only successful trajectories to mandatory real-robot verification, where a large MLLM judges execution evidence as PASS, FAIL, or UNCERTAIN and only PASS candidates are published.
5. **A prototype and evaluation protocol.** The prototype covers procedural MuJoCo reconstruction and automatic structured-data generation across six manipulation tasks. We provide explicit placeholders for per-task real-validation yield, MLLM verifier reliability, final real-robot VLM success, calibration accuracy, ablations, and production cost.

### 2. Related Work

#### 2.1 Embodied Models and Robot Data

Embodied multimodal models connect language and visual reasoning to physical behavior. PaLM-E injects continuous embodied observations into a language model \cite{ref5}, while RT-2 transfers web-scale vision-language knowledge to robotic actions \cite{ref4}. The Open X-Embodiment effort aggregates data across robots and tasks to support more general robotic learning \cite{ref3}. These works show the importance of scale and diversity, but the underlying data still require demonstrations, action logs, or task-specific processing.

Our work targets a complementary layer: automatic production of image–instruction–plan triples with spatial supervision labels. It does not assume that a large demonstration dataset already exists. Instead, the source supervision is the state of a reconstructed simulator. The learned model predicts an interpretable plan, and a deterministic controller executes it. This separation also permits direct measurement of plan correctness, target localization error, and execution success.

#### 2.2 Simulation, Synthetic Data, and Sim-to-Real Transfer

MuJoCo provides efficient contact-rich physics simulation \cite{ref1}, and robosuite supplies standardized manipulation environments and controllers \cite{ref2}. RoboCasa scales simulated everyday tasks through diverse scenes and objects \cite{ref15}. Domain randomization varies visual or physical properties to improve transfer from simulation to reality \cite{ref8,ref9}. These approaches typically begin with an existing simulator and generate synthetic observations from it.

We begin with unlabeled real images and construct a simulation that preserves task-relevant geometry. This real-to-simulation direction provides a bridge between real appearance and exact simulated state. Once the scene exists, conventional domain randomization remains useful: textures, lighting, camera viewpoints, object layouts, and dynamics can be varied without new manual labels. The key difference is that the initial scene and its coordinate system are anchored to a physical observation.

#### 2.3 Generative Simulation and LLM-Produced Robot Programs

LLMs can generate executable robot programs, as demonstrated by Code as Policies \cite{ref10}. RoboGen uses generative models to propose tasks, scenes, and learning procedures for automated robot learning \cite{ref7}. MimicGen generates large datasets by transforming a smaller set of human demonstrations into new scene configurations \cite{ref6}. These systems reduce human effort, but they either assume demonstrations, focus primarily on simulation creation, or generate tasks rather than aligning real images with spatial supervision labels.

Our pipeline uses code generation as a scene-construction mechanism. Generated code is valuable because it is parametric and reusable: dimensions, object poses, camera configurations, materials, and contact points remain explicit variables. A category-level program can be instantiated for a new object without repeating the full modeling process. The resulting scene is not the final product; it is an intermediate representation from which spatial supervision labels and executable trajectories are derived.

#### 2.4 Automatic Perception and Spatial Supervision Generation

Open-vocabulary detection and segmentation models such as Grounding DINO and Segment Anything can provide object proposals and masks without task-specific human annotation \cite{ref11,ref12}. Such models can supply correspondences for reconstruction, but their outputs are not automatically metrically accurate. Camera fitting, multi-view consistency, and scale anchoring remain necessary.

Our spatial supervision labels differ from conventional pseudo-labels. A pseudo-label is usually predicted directly by another model from the observation. Here, high-level perception can be model-generated, but the final spatial supervision labels are computed from explicit scene geometry and task rules. Execution then tests their physical validity. This produces an auditable chain from image evidence to scene state, from scene state to action plan, and from action plan to success or failure.

#### 2.5 Neural Scene Reconstruction

NeRF and 3D Gaussian Splatting reconstruct high-quality appearance from multiple views \cite{ref13,ref14}. Although these representations are powerful for rendering, photorealism alone does not yield collision geometry, object-centric state, or contact points suitable for manipulation. Our prototype instead uses editable primitives and meshes in MuJoCo. Neural reconstruction could complement this pipeline by providing geometry or appearance, but the optimization target remains action sufficiency rather than rendering quality alone.

### 3. Problem Formulation and Design Principles

**Real-image grounding is a defining input constraint.** For each physical scene, the framework receives one or more unlabeled real 2D images rather than starting from text-only generation or unconditional synthetic scene sampling. These images provide the visual appearance, object evidence, spatial layout, and camera observations from which the executable simulation is reconstructed. Simulation is an intermediate representation for computing spatial supervision and verifying action plans; it does not replace the real-image origin of the data. Rendered views and randomized layouts derived from the reconstructed scene remain traceable to their real input image group and are reported separately from real observations.

#### 3.1 Real-Image-Grounded Training Sample and Output Space

For task \\(\tau\\), a training sample is

\\[
d = (I, \ell, Y, m),
\\]

where \\(I\\) is an RGB observation, \\(\ell\\) is a language instruction, \\(Y\\) is a structured action plan, and \\(m\\) contains metadata such as task identity, camera parameters, coordinate convention, and verification provenance. No field in \\(Y\\) is manually annotated. We use **spatial supervision labels** to denote geometric targets such as contact points, placement coordinates, alignment points, rotation pivots, and paths; the structured action plan organizes these targets into executable primitives.

A plan consists of ordered primitives:

\\[
Y = \\{a_1, a_2, \ldots, a_K\\}.
\\]

Each primitive contains a type, a short description, and optional spatial arguments. Spatial targets are three-dimensional coordinates in the robot base frame, expressed in integer centimeters, together with orientation fields where required.

For grasping, two targets \\(p_1\\) and \\(p_2\\) represent the opposing finger contact points. Their midpoint defines the grasp center, and their connecting direction defines the closing axis. Other primitives use placement centers, alignment points, rotation pivots, or paths. The VLM predicts the plan; it does not directly consume simulator ground truth at evaluation time.

#### 3.2 The Meaning of Zero Human Annotation

We define zero human annotation at the level of spatial supervision and action content. The pipeline does not ask a person to draw bounding boxes, click landmarks, measure contact points, provide coordinates, write action sequences, or correct individual spatial supervision labels. These operations are replaced by pretrained perception, generated code, geometric computation, and execution-based verification. Mandatory real-robot verification also requires no per-sample human success judgment: a large MLLM evaluates recorded execution evidence against a fixed task-specific success rubric. Its verdict filters automatically generated samples rather than creating geometric labels or action plans.

The definition does not eliminate one-time engineering inputs. A task schema, controller, safety envelope, success rubric, and verifier prompt must still be specified. A known object size or calibrated reference may be supplied to recover metric scale. Real-robot trials require human safety oversight even though success classification is automated. Reporting these costs separately prevents “zero annotation” from being confused with “zero human effort.”

#### 3.3 Task-Centric Sufficient Reconstruction

Let \\(S\\) be a reconstructed scene and let \\(Q_\tau(S)\\) denote the task-relevant information that can be derived from it. Reconstruction is sufficient when

\\[
Q_\tau(S) \approx Q_\tau(S^{*}),
\\]

where \\(S^{*}\\) is the physical scene and \\(Q_\tau\\) includes only quantities needed to execute task \\(\tau\\). For a cube-lifting task, these quantities include cube pose, dimensions, support surface, reachable contact faces, camera calibration, and robot-frame alignment. The exact wood grain, invisible rear surfaces, or unrelated background objects need not match.

This principle changes the optimization objective. Instead of maximizing visual similarity over every pixel, we prioritize projection consistency for task-relevant landmarks, physically valid contacts, correct metric dimensions, and successful execution. Appearance remains important for VLM training, but it is not a substitute for geometric correctness.

### 4. Method

#### 4.1 Pipeline Overview

```mermaid
flowchart LR
    A["Unlabeled real images"] --> B["Automatic object perception<br/>masks and correspondences"]
    B --> C["Code-generating LLM<br/>procedural scene program"]
    L["Reusable asset library"] <--> C
    C --> D["Parametric Sim3D scene"]
    D --> E["Multi-view calibration<br/>and metric-scale anchoring"]
    A --> E
    E --> F["Explicit object and camera state"]
    F --> G["Spatial supervision label generation<br/>contacts, targets, pivots, paths"]
    G --> H["Task planner and controller"]
    H --> I{"Simulation success?"}
    I -- "No" --> J["Reject or revise candidate"]
    I -- "Yes" --> K["Simulation-verified candidate pool"]
    K --> M["Layout and appearance randomization"]
    M --> G
    K --> N["Real-robot execution<br/>realizability and safety checked"]
    N --> O{"Large MLLM real-execution verdict<br/>PASS / FAIL / UNCERTAIN"}
    O -- "FAIL / UNCERTAIN" --> P["Reject positive sample<br/>log rejection diagnostics"]
    O -- "PASS" --> Q["Real-verified dataset"]
    Q --> R["Embodied VLM training"]
    R --> S["Held-out real-robot evaluation"]

    classDef input fill:#5B9BD5,stroke:#2E75B6,color:#fff
    classDef scene fill:#C5E0B4,stroke:#70AD47
    classDef label fill:#FFE699,stroke:#BF8F00
    classDef verify fill:#F4B183,stroke:#C65911
    classDef data fill:#B4A7D6,stroke:#8064A2

    class A,B input
    class C,D,E,F,L scene
    class G,H label
    class I,J,N,O,P verify
    class K,M,Q,R,S data
```

*Fig. 2. Detailed implementation overview of the proposed agentic data factory. Scene generation and calibration produce explicit state; state produces spatial supervision labels; a large MLLM produces three-way real-execution verdicts that drive rejection or publication. No stage requires manual geometric labels, action sequences, or per-sample human success judgments.*

Agentic orchestration is what turns these components into an automated collection system rather than an isolated scene-generation tool. The controller selects asset reuse or new scene construction, invokes calibration and candidate generation, executes the resulting plans, and uses verification feedback to reject, revise, or publish each candidate. Simulation generation and filtering require no manual geometric annotation or trajectory demonstrations. In the mandatory real-robot stage, a large MLLM judges recorded execution evidence and returns PASS, FAIL, or UNCERTAIN; this replaces per-sample human success review and remains quality control rather than manual trajectory collection. Human input is limited to reusable task specifications, success rubrics, calibration inputs where required, verifier configuration, and safety oversight.

The pipeline maintains a **simulation-verified candidate pool** containing plans that pass physics simulation. This pool is an intermediate representation, not the final positive training dataset. Candidates intended for publication must undergo real-robot execution, and only those judged PASS by the MLLM verifier enter the **real-verified dataset**. Simulation-only data may be retained for ablations or diagnostics, but cannot bypass real verification in the proposed production path.

#### 4.2 Procedural Real2D-to-Sim3D Reconstruction

Given one or more real images, the LLM receives a scene-construction prompt and produces a procedural program. In the current prototype, the output is MuJoCo MJCF rather than a monolithic neural representation. Blender can serve the same role when mesh authoring or high-quality rendering is required; the essential requirement is an editable, programmatic scene with explicit object state.

The generator follows four rules:

1. **Decompose by object.** Complex scenes are reconstructed one object at a time and then composed. This simplifies debugging and prevents errors in one object from forcing a complete scene rewrite.
2. **Reuse by category.** Parametric templates represent cuboids, cylinders, containers, cables, articulated parts, and task-specific objects. A new instance changes dimensions, pose, material, or control points rather than requiring a new program.
3. **Model only what matters.** Task-irrelevant clutter and partially visible background elements may be omitted. Decorative geometry can be excluded from collision simulation when contact fidelity is unnecessary.
4. **Keep state explicit.** Dimensions, object poses, camera parameters, mesh vertices, material properties, and scale factors remain inspectable variables rather than being hidden inside an opaque renderer.

The cluttered-desktop prototype illustrates selective reconstruction of rigid objects, static furniture, textures, and cables. The octopus prototype uses an ellipsoidal body and eight continuous swept leg meshes, a textured cube with per-face UV coordinates, a desk, two walls, a handle slot, and a decorative cable. The generator also supports a physical sanity check that advances the MuJoCo simulation and detects free bodies falling through the desk.

| Real photograph | Procedural MuJoCo reconstruction |
|---|---|
| ![Cluttered desktop photograph](../reference.jpg) | ![Cluttered desktop reconstruction](../snapshot.png) |

*Fig. 3. Qualitative reconstruction of a cluttered desktop. The purpose is to expose object geometry and spatial state, not to reproduce every texture or peripheral detail.*

| Real photograph | Procedural MuJoCo reconstruction |
|---|---|
| ![Octopus and cube photograph](../1.jpg) | ![Octopus and cube reconstruction](../octopus_snapshot.png) |

*Fig. 4. Qualitative reconstruction of the octopus-shaped massager and green cube. The reconstructed state supplies explicit poses and dimensions for downstream label generation.*

#### 4.3 Automatic Correspondence and Multi-View Calibration

Scene code provides geometry, but image alignment determines whether its coordinates are useful. In the automated pipeline, pretrained detection, segmentation, and vision-language models propose object identities, masks, semantic keypoints, and contour extrema. These predictions are converted into correspondences without manually clicked labels. Low-confidence or inconsistent observations can be rejected or carried as uncertainty into candidate generation.

Let \\(\Theta_s\\) denote shared scene parameters, including object dimensions and poses and static environment structure. Let \\(\Theta_{c,v}\\) denote the extrinsic parameters of view \\(v\\), and let \\(f\\) be a shared vertical field of view for images captured by the same device. For an automatically observed image point \\(\hat{u}_{v,i}\\) corresponding to model point \\(X_i\\), calibration minimizes

\\[
\min_{\Theta_s,\\{\Theta_{c,v}\\},f}
\sum_{v}\sum_{i}
\rho\left(\left\\|\pi(\Theta_{c,v},f,\Theta_s,X_i)-\hat{u}_{v,i}\right\\|_2^2\right)
+\lambda R(\Theta_s),
\\]

where \\(\pi\\) is the camera projection, \\(\rho\\) is a robust loss, and \\(R\\) contains physical priors such as support-plane constraints, positive dimensions, bounded orientations, and nonpenetration preferences. The current prototype uses numerical Jacobians and Levenberg–Marquardt least squares for this type of fitting.

Joint multi-view calibration is important because a single view contains weakly identifiable directions. Camera distance, field of view, and lateral object spacing can vary together while producing similar image projections. Independent single-view fits can therefore encode camera error into object assets. Sharing object coordinates across views and using a common field of view for the same physical camera reduce this ambiguity. After the shared asset is calibrated, a new view can freeze the scene and optimize only camera parameters. If one object moves, only its planar position and yaw need be released.

Calibration quality should be evaluated with more than aggregate reprojection error. The pipeline records per-observation residuals, compares initial and optimized costs, checks cross-view triangulation consistency, and tests whether the same physical point maps to consistent world coordinates. A low aggregate residual is insufficient if an observation group has accidentally been omitted from the objective.

#### 4.4 Metric-Scale Anchoring

Projection geometry alone does not determine absolute scale. If a reference object has modeled length \\(L_{\text{model}}\\) and known physical length \\(L_{\text{real}}\\), the global scale is

\\[
\alpha = \frac{L_{\text{real}}}{L_{\text{model}}}.
\\]

All spatial lengths—including body positions, geometry sizes, mesh vertices, capsule endpoints, camera positions, and light positions—are multiplied by \\(\alpha\\). Directions, rotations, texture coordinates, and field of view remain unchanged. In the octopus prototype, the green cube provides a known physical edge length of 2.5 cm, which anchors the complete scene in meters.

A known dimension is a calibration input, not a per-sample action annotation. When no reliable dimension is available, the system can propose a size from an object catalog or generative prior, but the resulting scale uncertainty must be reported and should be included in real verification. Unknown scale should not be silently presented as metric truth.

#### 4.5 Asset Reuse and Low-Cost Data Expansion

Reconstructing every image with a new LLM call is slow and token-intensive. The pipeline therefore separates three layers:

- **Geometry programs:** reusable procedural code and object-category templates;
- **Scene assets:** calibrated dimensions, static structure, and stable object poses;
- **View and state parameters:** camera extrinsics and the poses of objects that actually moved.

For a new image of the same scene, geometry code remains unchanged and the shared asset is frozen. Only the new camera is fitted. If a movable object changes location, its small parameter subset is fitted while the rest of the scene remains fixed. Generated meshes, textures, scene programs, and calibration results are cached for later use.

Once a scene is valid, additional synthetic samples can be produced without further LLM scene-generation calls. Object positions, orientations, colors, textures, lighting, camera viewpoints, and task parameters are sampled programmatically. Each candidate still undergoes physical and execution checks. This separates the expensive semantic modeling step from the comparatively cheap data expansion step.

| View 1 render | View 2 render | View 3 render |
|---|---|---|
| ![Calibrated view 1](../octopus_snapshot.png) | ![Calibrated view 2](../octo_cam2.png) | ![Calibrated view 3](../octo_cam3.png) |

*Fig. 5. Multi-view scene variants generated from shared procedural assets. The third view also contains a moved cube, illustrating that camera relocalization and movable-object updates can reuse the same scene program.*

#### 4.6 From Scene State to Spatial Supervision Labels and Action Plans

The LLM is not required to regress contact coordinates directly from an image. Instead, it generates task-specific geometric programs that query exact rigid-body state in the simulator—object centers, orientations, dimensions, contact faces, and support structure—and convert these quantities into spatial supervision labels. For a graspable object with center \\(c\\), selected contact-axis unit vector \\(a\\), and surface offset \\(h\\), an initial opposing contact pair is

\\[
p_1 = c + h a + \delta_z e_z, \qquad
p_2 = c - h a + \delta_z e_z,
\\]

where \\(\delta_z\\) adjusts contact height and \\(e_z\\) is the vertical unit vector. The grasp center and closing direction are

\\[
g = \frac{p_1+p_2}{2}, \qquad
d = \frac{p_2-p_1}{\\|p_2-p_1\\|_2}.
\\]

Candidate axes are ranked by visible contact faces, object orientation, gripper aperture, collision risk, wrist limits, and inverse-kinematics feasibility. The same geometry yields robot-base XYZ labels through a fixed frame transformation, providing an auditable source of truth for all spatial targets.

Task programs compose these spatial quantities into complete plans:

- **Lift:** approach the contact pair, descend, close the gripper, lift to the instructed height, and stabilize.
- **Stack:** grasp the source object, transport it above the target, align centers, descend, release, and retreat.
- **PickPlace:** select each object, compute its grasp pair, and place it in the corresponding bin or compartment.
- **NutAssembly:** grasp the nut handle, align the nut center with the matching peg, and lower it into place.
- **Door:** compute a side-grasp pose, a handle pivot, and a hinge pivot; rotate around the appropriate pivot in sequence.
- **Wipe:** derive a tool path over the stain and execute contact motion along the supporting surface.

A generated plan is not automatically accepted as a training label. The controller executes it in the same physics simulator whose rigid-body geometry produced the grasp, and task-specific predicates test the final state. Geometric synthesis and automatic verification therefore occur in one executable representation. Only successful trajectories enter the simulation-verified candidate pool; publication as a positive example still requires the real-robot check in Section 4.7. Following the current data format, each successful trajectory contributes its initial RGB frame and the complete remaining plan from that frame; intermediate-frame duplication is unnecessary. Failed trajectories are excluded from the positive dataset but retained as diagnostics.

#### 4.7 MLLM-Based Real-Robot Verification as a Label Quality Filter

Simulation filters impossible plans, but it cannot eliminate all errors caused by incomplete geometry, uncertain scale, inaccurate contact models, or calibration drift. We therefore require real-robot verification for every candidate released as a positive training sample. Simulation success alone is insufficient for publication.

For each candidate, the system captures an unlabeled real observation, transforms the generated plan into robot coordinates, checks workspace and safety constraints, and executes the plan. It records execution evidence \\(E_{\mathrm{real}}\\), including before-, during-, and after-execution images or video from one or more cameras and, when available, robot state, gripper aperture, and force or tactile summaries. A large MLLM verifier \\(V\\) receives this evidence together with the language instruction \\(\ell\\) and a fixed task-specific success rubric \\(C_\tau\\):

\\[
v = V(\ell, C_\tau, E_{\mathrm{real}}) \in \\{\mathrm{PASS}, \mathrm{FAIL}, \mathrm{UNCERTAIN}\\}.
\\]

The rubric preserves the task-success semantics used in simulation while replacing simulator state with real execution evidence. PASS requires the available evidence to support every required condition; FAIL denotes an observed violation; and UNCERTAIN denotes insufficient or ambiguous evidence, such as severe occlusion or missing frames. Only PASS candidates enter \\(\mathcal{D}_{\mathrm{real}}\\). FAIL and UNCERTAIN candidates are excluded from the positive dataset; UNCERTAIN may trigger another observation or execution attempt, but does not fall back to routine human review.

Sensor-derived measurements can be supplied to the MLLM as structured evidence, while deterministic safety interlocks independently enforce workspace bounds, collision limits, and emergency stops. The MLLM cannot override a safety stop. Its model version, prompt, evidence references, and verdict are logged for reproducibility, and the verifier remains separate from the embodied VLM being trained. This stage decides whether an automatically generated sample enters the verified dataset; it does not create geometric labels or action plans.

Real verification is particularly useful when reconstruction admits several plausible solutions. The generator can sample or “shuffle” uncertain parameters—such as depth, object dimensions, contact height, grasp axis, or approach offset—while keeping each candidate compatible with the observed image and current physical setup. Candidates judged PASS are retained; FAIL and UNCERTAIN candidates are not published as positive samples. Arbitrary synthetic layout randomization belongs to the simulation branch unless the physical scene can also be reset to the corresponding layout.

This stage yields two metrics that must not be confused. **Real-validation pass rate** measures how many generated candidates receive PASS after physical execution. **Final real-robot success rate** measures how often the trained VLM receives PASS on held-out physical tasks. A low candidate pass rate may still produce a useful high-quality dataset, while a high candidate pass rate does not by itself demonstrate verifier correctness or trained-model generalization.

#### 4.8 Complete Data Production Algorithm

```text
Algorithm 1. Agentic Zero-Annotation Data Production with Execution Verification

Require: Unlabeled real images U, task specifications T,
         reusable asset library A, scene-generating LLM M,
         large MLLM real-execution verifier V,
         maximum candidates per scene C
Ensure: Real-verified dataset D_real and verification logs;
        D_sim is an internal simulation-passed candidate pool

1.  D_sim ← ∅; D_real ← ∅
2.  for each image group U_s from the same physical scene do
3.      O ← AutomaticPerception(U_s)       // objects, masks, correspondences
4.      if a compatible asset exists in A then
5.          S ← LoadAsset(A)
6.          Fit new camera parameters and only the moved-object parameters
7.      else
8.          P ← M.GenerateOrReuseSceneProgram(U_s, O, A)
9.          S ← BuildSimulation(P)
10.         Jointly calibrate shared scene assets and view-specific cameras
11.         Store the calibrated program and asset in A
12.     end if
13.     Anchor metric scale using a known dimension, if available
14.     Run model-loading, projection, nonpenetration, and physics checks
15.     for task τ compatible with S do
16.         for candidate c = 1, ..., C do
17.             Y_c ← GeneratePlanFromState(S, τ, c)
18.             if ExecuteInSimulation(S, Y_c, τ) succeeds then
19.                 d_c ← FormatSample(S, τ, Y_c, provenance="sim-verified")
20.                 D_sim ← D_sim ∪ {d_c}
21.                 if not IsRealizableAndSafe(S, Y_c, τ) then
22.                     continue // cannot enter the published dataset
23.                 end if
24.                 I_real ← CaptureUnlabeledRealObservation()
25.                 r ← ExecuteOnRealRobot(I_real, Y_c, τ) // required
26.                 v ← MLLMVerify(V, r, τ) // PASS / FAIL / UNCERTAIN
27.                 if v == PASS then // no human success judgment
28.                     d_real ← FormatSample(I_real, τ, Y_c,
29.                                           provenance="real-verified")
30.                     D_real ← D_real ∪ {d_real}
31.                 end if
32.                 LogExecution(r, v, calibration state, candidate parameters)
33.             end if
34.         end for
35.     end for
36. end for
37. Validate schemas, sample IDs, image references, and success counts
38. Publish D_real with simulation provenance from D_sim
39. return D_real
```

The algorithm never requests a human spatial supervision label, action sequence, or success judgment for an individual sample. Human-defined task specifications, success rubrics, verifier configuration, and safety constraints are fixed inputs, while spatial supervision labels and plans are generated automatically. Publication requires real execution and an MLLM verdict of PASS; FAIL and UNCERTAIN candidates are not published, although UNCERTAIN can trigger a retry with additional evidence.

#### 4.9 Prototype Implementation and Current Boundary

The `real2d_to_sim3d` prototype implements procedural MJCF generation, reusable camera and object configurations, global metric scaling, MuJoCo loading, physics sanity checks, and off-screen rendering. It contains qualitative examples for both a cluttered desk and the multi-view octopus scene. Camera fitting in this prototype has used image landmarks; general-purpose replacement of all such landmarks by automatic perception is part of the full pipeline rather than a completed result.

The surrounding `Robotic-Arm-World` repository provides automatic data collection and evaluation infrastructure based on robosuite and a Panda arm. The collectors derive plans and spatial supervision labels from simulator state, discard unsuccessful trajectories, and publish `image`, `instruction`, and `answer` fields. Evaluation uses robot-base XYZ coordinates, deterministic plan execution, and vLLM-served VLM inference \cite{ref16}. This infrastructure demonstrates the spatial supervision generation and execution components, but it should not be interpreted as evidence that arbitrary real photographs are already converted into real-verified datasets end to end. Likewise, MLLM-based real-robot success verification is a specified component of the full framework whose accuracy on physical executions remains to be measured.

### 5. Experimental Protocol and Results

All quantitative cells marked **TBD** are placeholders for future measurements. They are not predictions, estimates, or claims of completed real-robot experiments. Simulation-only results, when added, will be labeled separately from real-robot results.

#### 5.1 Research Questions

We organize evaluation around six questions:

- **RQ1 — Reconstruction:** Does task-centric reconstruction recover sufficiently accurate poses, dimensions, and camera alignment?
- **RQ2 — Data validity:** What percentage of automatically generated candidates passes simulation and receives MLLM PASS verdicts after real-robot execution for each task?
- **RQ3 — Downstream performance:** What final real-robot success rate does an embodied VLM achieve after training on the generated data?
- **RQ4 — Reuse and scale:** How much computation, time, and LLM token usage are saved by reusable scene programs and frozen assets, and what additional MLLM verification cost is incurred?
- **RQ5 — Verification value:** Do simulation filtering and MLLM-based real-robot filtering improve downstream performance compared with unfiltered automatic labels?
- **RQ6 — Verifier reliability:** How often does the MLLM falsely accept failed executions, reject successful executions, or return UNCERTAIN?

#### 5.2 Tasks and Experimental Setup

The evaluation covers Lift, Stack, PickPlace, NutAssembly, Door, and Wipe. PickPlace and NutAssembly should report both single-object and multi-object settings because the latter test whether the model preserves target identity and ordering. Stack can additionally include unstacking and reversed-instruction variants to test whether the model follows the requested transformation rather than memorizing a fixed behavior.

| Configuration item | Setting |
|---|---|
| Simulation robot | Panda in robosuite |
| Real robot and gripper | **TBD** |
| VLM backbone and parameter count | **TBD** |
| Real-robot success verifier | Large MLLM; backbone and decoding settings **TBD** |
| Verifier prompt and input evidence | Fixed task rubric; images/video and optional robot-state summary **TBD** |
| Training framework and serving stack | **TBD**; vLLM-compatible evaluation |
| Real camera model and intrinsics | **TBD** |
| Hand–eye / robot-base calibration | **TBD** |
| Metric scale reference | Known object dimension; object and tolerance **TBD** |
| Number of source real scenes | **TBD** |
| Number of source images per scene | **TBD** |
| Simulation-verified samples per task | **TBD** |
| Real-verified samples per task | **TBD** |
| Training mixture and sampling weights | **TBD** |
| Held-out real scenes and layouts | **TBD** |
| Random seeds | **TBD** |
| Safety limits and emergency-stop protocol | **TBD** |

*Table 1. Experimental configuration. Real and synthetic data splits must be disjoint at the physical-scene level, not merely at the image level.*

Task success has a binary task-level definition, while the MLLM verifier returns PASS, FAIL, or UNCERTAIN to represent evidence uncertainty. The verifier applies a fixed task-specific rubric to a fixed observation protocol rather than deciding success ad hoc. The exact thresholds are fixed before evaluation: Lift requires the target object to exceed a specified height; Stack requires stable placement on the target; PickPlace requires the correct object in the correct receptacle; NutAssembly requires engagement with the matching peg; Door requires a specified angular displacement; and Wipe requires a specified stain-removal ratio. Thresholds, prompts, and observation sources are reported for reproducibility. Only PASS counts as success; UNCERTAIN remains visible in the logs and evaluation statistics.

#### 5.3 Metrics

**Reprojection error.** For observed point \\(\hat{u}_i\\) and projected point \\(u_i\\), we report pixel RMS:

\\[
E_{\mathrm{px}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\\|u_i-\hat{u}_i\\|_2^2}.
\\]

Normalized RMS, maximum residual, and per-object residual distributions are also reported to reveal errors hidden by averaging.

**Metric geometry error.** For a measured physical distance \\(L^{*}\\) and reconstructed distance \\(L\\), we report absolute error in millimeters and relative error. For contact points, we report \\(p_1\\), \\(p_2\\), and grasp-center errors separately when independent measurements are available.

**Simulation collection yield.** If \\(N_{\mathrm{sim}}^{\mathrm{pass}}\\) candidates pass simulation out of \\(N_{\mathrm{sim}}^{\mathrm{attempt}}\\) attempts, then

\\[
Y_{\mathrm{sim}} = 100\\% \times \frac{N_{\mathrm{sim}}^{\mathrm{pass}}}{N_{\mathrm{sim}}^{\mathrm{attempt}}}.
\\]

**Per-task real-validation pass rate.** For task \\(\tau\\),

\\[
V_\tau = 100\\% \times \frac{N_{\tau,\mathrm{real}}^{\mathrm{pass}}}{N_{\tau,\mathrm{real}}^{\mathrm{attempt}}}.
\\]

This is the requested percentage of generated data accepted through MLLM-based real-robot verification. The denominator includes every real execution attempt, including FAIL and UNCERTAIN outcomes; reporting only successful samples would artificially inflate the yield.

**MLLM verifier reliability.** On a small independently audited reference set, used only to evaluate the verifier rather than to accept individual production samples, we report false-acceptance rate, false-rejection rate, UNCERTAIN rate, and automatic coverage \\((N_{\mathrm{PASS}}+N_{\mathrm{FAIL}})/N_{\mathrm{attempt}}\\). False acceptance is especially important because it can contaminate the published positive dataset. We report per-task confusion matrices and compare verifier backbones, prompts, and evidence configurations under the same audit protocol.

**Final real-robot success rate.** For the trained VLM on held-out physical trials,

\\[
S_\tau = 100\\% \times \frac{N_{\tau,\mathrm{VLM}}^{\mathrm{success}}}{N_{\tau,\mathrm{VLM}}^{\mathrm{trial}}}.
\\]

We report Wilson confidence intervals for binomial rates and both micro-average and macro-average performance across tasks. Plan-parse rate, plan-structure match, target localization error, controller failure rate, and safety-stop count are reported as separate diagnostics rather than being folded into task success.

#### 5.4 Per-Task Real-Robot Validation of Generated Data

Each row below starts from automatically generated candidate spatial supervision labels, not from human demonstrations. “Real attempts” counts all candidates executed on the physical robot, “Real passed” counts MLLM PASS verdicts, and “Uncertain” counts executions with insufficient evidence. Only PASS candidates enter the real-verified positive dataset; FAIL and UNCERTAIN candidates remain excluded.

| Task | Candidate plans generated | Real attempts | Real passed | Uncertain | Real-validation pass rate |
|---|---:|---:|---:|---:|---:|
| Lift | TBD | TBD | TBD | TBD | **TBD%** |
| Stack | TBD | TBD | TBD | TBD | **TBD%** |
| PickPlaceSingle | TBD | TBD | TBD | TBD | **TBD%** |
| PickPlace multi-object | TBD | TBD | TBD | TBD | **TBD%** |
| NutAssemblySingle | TBD | TBD | TBD | TBD | **TBD%** |
| NutAssembly multi-nut | TBD | TBD | TBD | TBD | **TBD%** |
| Door | TBD | TBD | TBD | TBD | **TBD%** |
| Wipe | TBD | TBD | TBD | TBD | **TBD%** |
| **Overall (micro)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD%** |
| **Overall (macro by task)** | — | — | — | — | **TBD%** |

*Table 2. Percentage of automatically generated candidates receiving MLLM PASS verdicts after real-robot execution. Counts and rates will be computed from raw execution and verifier logs.*

To diagnose reconstruction uncertainty, Lift will additionally report candidate yield before and after scale anchoring, as well as the yield distribution over contact-height and grasp-axis perturbations. This experiment directly tests whether physical execution can select correct labels from a set of automatically generated alternatives.

#### 5.5 Final Real-Robot Success of the Trained VLM

Final evaluation uses unseen physical scenes, objects, layouts, and camera configurations according to the split in Table 1. The model receives only the real RGB image and instruction. Its predictions are expressed directly in the robot base frame and converted to the controller's coordinate conventions when required. The controller and evaluation protocol remain fixed across compared methods. The same frozen MLLM verifier and task rubrics judge all methods. Successes count only PASS verdicts; UNCERTAIN trials remain in the denominator and are conservatively counted as not confirmed successful in the main success rate, with the UNCERTAIN rate reported separately.

| Task | Trials | Successes | Success rate |
|---|---:|---:|---:|
| Lift | TBD | TBD | **TBD%** |
| Stack | TBD | TBD | **TBD%** |
| PickPlaceSingle | TBD | TBD | **TBD%** |
| PickPlace multi-object | TBD | TBD | **TBD%** |
| NutAssemblySingle | TBD | TBD | **TBD%** |
| NutAssembly multi-nut | TBD | TBD | **TBD%** |
| Door | TBD | TBD | **TBD%** |
| Wipe | TBD | TBD | **TBD%** |
| **Overall (micro)** | **TBD** | **TBD** | **TBD%** |
| **Overall (macro by task)** | — | — | **TBD%** |

*Table 3. Final real-robot execution success of the trained embodied VLM. These entries are intentionally unfilled and must not be inferred from simulation success or candidate validation yield.*

#### 5.6 Reconstruction and Coordinate Alignment

| Scene / view | Automatic correspondence rate | Reprojection RMS (px) | Cross-view consistency (mm) | Scale error (%) | Grasp-center error (mm) |
|---|---:|---:|---:|---:|---:|
| Cluttered desktop | TBD | TBD | N/A or TBD | TBD | TBD |
| Octopus scene, view 1 | TBD | TBD | TBD | TBD | TBD |
| Octopus scene, view 2 | TBD | TBD | TBD | TBD | TBD |
| Octopus scene, moved-cube view | TBD | TBD | TBD | TBD | TBD |
| Additional held-out scenes | TBD | TBD | TBD | TBD | TBD |

*Table 4. Reconstruction quality. Qualitative image similarity is reported separately from geometric and coordinate accuracy.*

An additional calibration ablation compares independent single-view fitting, joint multi-view fitting without shared intrinsics, and joint fitting with shared field of view. We also compare complete re-fitting for every image against frozen-asset camera relocalization. These comparisons test whether asset reuse improves both efficiency and physical consistency.

#### 5.7 Ablations and Baselines

We compare the following data-production settings while keeping model architecture, optimization budget, controller, and real evaluation protocol fixed:

1. **Generic simulation only:** conventional synthetic environments without Real2Sim alignment;
2. **Real2Sim, unfiltered:** automatic labels published without execution filtering;
3. **Real2Sim + simulation filter:** only simulation-successful plans are retained;
4. **Real2Sim + simulation and mandatory real filter:** the proposed setting, in which only real-successful candidates are published; the preceding settings are ablation baselines rather than valid variants of the proposed production path;
5. **Human demonstration baseline:** an annotation budget matched in wall-clock time, samples, or cost, with the chosen matching rule reported explicitly.

| Data setting | Published samples | Real trials | Final real success rate | Median grasp error (mm) | Failure breakdown |
|---|---:|---:|---:|---:|---|
| Generic simulation only | TBD | TBD | **TBD%** | TBD | TBD |
| Real2Sim, unfiltered | TBD | TBD | **TBD%** | TBD | TBD |
| + simulation filter | TBD | TBD | **TBD%** | TBD | TBD |
| + real filter | TBD | TBD | **TBD%** | TBD | TBD |
| Human demonstration baseline | TBD | TBD | **TBD%** | TBD | TBD |

*Table 5. Downstream ablations. The comparison isolates the effect of data provenance and verification rather than changing the controller.*

Further component ablations remove metric-scale anchoring, multi-view calibration, object-pose updates, contact-candidate sampling, and layout randomization. Verifier ablations compare before/after images with execution video, single-view with multi-view evidence, and the inclusion of robot-state summaries. A scale-matched experiment uses the same number of published samples for every setting, while a compute-matched experiment uses the same generation and robot-time budget. Both are necessary because filtering changes dataset size as well as quality.

#### 5.8 Production Efficiency and Human Effort

| Stage or strategy | Scenes / samples | Wall-clock time | GPU/CPU hours | LLM/MLLM tokens | Real-robot minutes | Human annotation minutes |
|---|---:|---:|---:|---:|---:|---:|
| New scene, full generation and calibration | TBD | TBD | TBD | TBD | TBD | TBD |
| New view, frozen scene asset | TBD | TBD | TBD | TBD | TBD | TBD |
| New view with one moved object | TBD | TBD | TBD | TBD | TBD | TBD |
| Randomized expansion from cached asset | TBD | TBD | TBD | TBD | TBD | TBD |
| Real-robot candidate verification | TBD | TBD | TBD | TBD | TBD | TBD |
| Human demonstration baseline | TBD | TBD | TBD | TBD | TBD | TBD |

*Table 6. Production cost. The proposed system should report zero per-sample manual annotation and human success-review time, while still reporting MLLM verification cost, one-time engineering, calibration, and safety-supervision effort.*

We additionally report accepted samples per hour, accepted samples per million LLM/MLLM tokens, accepted samples per real-robot hour, verifier latency, and the fraction of generated code reused without modification. Scene-generation and verification tokens are reported separately. These measures test whether asset reuse addresses the cost of sending every image through a complete LLM scene-generation workflow and whether MLLM verification remains affordable at scale.

### 6. Discussion

#### 6.1 Why Photorealism Is Not the Primary Objective

The proposed pipeline deliberately separates visual fidelity from actionability. A visually approximate cube with correct dimensions and pose may provide better grasp supervision than a visually impressive reconstruction with an incorrectly calibrated camera. Conversely, a geometrically correct simulator with overly synthetic appearance may train a model that fails to recognize real objects. The appropriate objective therefore combines task-relevant geometry, coordinate alignment, and enough appearance diversity for transfer.

The real-observation branch is especially valuable: an automatically generated plan can be paired with an unlabeled real camera frame captured immediately before verified execution. This retains real appearance without asking a person to annotate that frame. Synthetic expansion supplies candidate diversity around the verified scene rather than replacing real observations entirely; any expanded candidate released as a positive sample must also pass real-robot verification in its corresponding physical layout.

#### 6.2 Execution as a Source of Supervision

Execution converts a physical outcome into a data-quality signal. A large MLLM judges the recorded evidence instead of asking a human whether a label “looks correct.” A contact pair can appear plausible in an image yet fail because of a few millimeters of error, gripper interference, or an unreachable wrist configuration. Simulation and real execution expose these errors directly.

However, verification is selective rather than corrective. A failed candidate does not automatically yield a negative spatial supervision label, because failure may arise from control, perception, calibration, or hardware rather than from the proposed contact geometry. We therefore discard failures from the positive dataset and retain structured logs for diagnosis. Treating all failures as negative training examples would require a more careful causal attribution.

#### 6.3 Where the Scaling Bottleneck Moves

Removing manual labels does not remove all costs. The bottleneck moves toward reliable perception, reusable scene programs, calibration, MLLM inference and evidence quality, physical resets, and robot operating time. LLM token consumption can be reduced by reusing code and assets, but real verification remains expensive and introduces hardware wear. A practical system should therefore use simulation to reject weak candidates before physical execution and generate only physically realizable variations intended for publication. Every published positive sample still requires real verification and an MLLM PASS verdict; simulation prefiltering reduces robot time without bypassing this requirement.

Candidate acceptance also changes the data distribution. Easy grasps are more likely to survive, which can produce a dataset enriched for reliable but insufficiently diverse behavior. Evaluation must include held-out difficult layouts, and training mixes should preserve verified hard cases when available. Pass rate alone is not a sufficient optimization target: maximizing it by generating only trivial candidates would harm downstream generality.

#### 6.4 Failure Attribution and Reproducibility

Every published sample should carry provenance: source image group, scene-program version, asset version, calibration residuals, scale anchor, candidate parameters, controller version, simulation result, MLLM verdict, verifier model and prompt versions, and execution-evidence references. Aggregate RMS should be accompanied by named residual groups so that missing observations cannot silently produce an apparently good fit. Dataset validation should check schema correctness, unique sample identifiers, image references, coordinate units, and consistency between success counts and published rows.

Real evaluation requires frozen test scenes and a frozen controller. Ground-truth simulator state may be used for oracle diagnostics or post-hoc error analysis, but not as hidden model input during normal evaluation.

#### 6.5 Safety and the Limits of Automation

Zero annotation does not imply unsupervised physical experimentation. Automatic execution requires workspace bounds, collision checks, velocity and force limits, emergency-stop hardware, and human safety oversight. The MLLM verifier cannot override these independent safety mechanisms. Novel objects or uncertain scenes should first be tested at low speed or in a restricted setup. These measures are one-time operational requirements, but their human time must still be included in the cost report.

### 7. Limitations

The current approach has several limitations. First, procedural reconstruction is most natural for rigid objects with recognizable geometry. Deformable objects, transparent materials, severe occlusion, thin structures, and open-world shapes remain difficult. Second, metric scale requires reliable calibration information; a predicted object size is not equivalent to a measured dimension. Third, automatic perception may produce incorrect correspondences, and multi-view optimization can converge to a geometrically consistent but physically wrong solution when observations are insufficient.

Fourth, the present prototype does not yet demonstrate general-purpose automatic landmark extraction or an end-to-end real-robot data factory. Its qualitative reconstructions establish feasibility of the intermediate representation, not final manipulation accuracy. Fifth, real verification is limited by automatic resets, observation quality, and MLLM reliability, particularly under occlusion and in multi-object tasks. False acceptance can contaminate positive data, false rejection reduces yield, and UNCERTAIN outcomes reduce automatic coverage; these errors require direct measurement rather than assuming that a large MLLM is an infallible oracle. Sixth, selection by physical success introduces bias toward easier configurations. Finally, simulation success cannot guarantee real success, and real-verified labels cannot by themselves guarantee VLM generalization. These limitations motivate the explicit evaluation protocol rather than unsupported claims of unlimited free data.

### 8. Conclusion

We presented an agentic zero-human-annotation framework for automated production of spatially grounded training data for embodied VLMs. Its central innovation is an automated collection loop that connects unlabeled observations, reusable procedural simulations, spatial supervision generation, execution-based verification, and dataset assembly without manual geometric labels or trajectory demonstrations. LLM-generated geometric programs derive two-finger contact positions and structured plans from explicit rigid-body state, execute the candidates in physics simulation, and retain only verified trajectories. Real-robot verification is mandatory for every published positive sample: a large MLLM replaces per-sample human success judgment with PASS, FAIL, or UNCERTAIN verdicts over recorded execution evidence, and only PASS candidates are released. Independent safety mechanisms and human safety oversight remain necessary. The reconstruction principle is task-centric: recover the geometry and coordinate alignment needed for action, rather than demanding complete photorealistic digital twins.

The prototype establishes procedural MuJoCo scene construction, multi-view asset reuse, metric-scale anchoring, and integration with automatic manipulation-data infrastructure. The proposed evaluation separates per-task real-validation yield, MLLM verifier reliability, and the final real-robot success of the trained VLM, and reserves all unmeasured results as TBD. If the full pipeline validates favorably, human effort can shift from repetitive per-image labeling and success review to reusable task definitions, asset programs, success rubrics, verifier configuration, and safety engineering.

### Reference

```
\bibitem{ref1}
Todorov E, Erez T, Tassa Y. MuJoCo: A physics engine for model-based control[C]//2012 IEEE/RSJ International Conference on Intelligent Robots and Systems. 2012: 5026-5033.

\bibitem{ref2}
Zhu Y, Wong J, Mandlekar A, et al. robosuite: A modular simulation framework and benchmark for robot learning[J]. arXiv preprint arXiv:2009.12293, 2020.

\bibitem{ref3}
Open X-Embodiment Collaboration. Open X-Embodiment: Robotic learning datasets and RT-X models[C]//2024 IEEE International Conference on Robotics and Automation. 2024.

\bibitem{ref4}
Brohan A, Brown N, Carbajal J, et al. RT-2: Vision-language-action models transfer web knowledge to robotic control[C]//Conference on Robot Learning. PMLR, 2023, 229: 2165-2183.

\bibitem{ref5}
Driess D, Xia F, Sajjadi M S M, et al. PaLM-E: An embodied multimodal language model[C]//International Conference on Machine Learning. PMLR, 2023, 202: 8469-8488.

\bibitem{ref6}
Mandlekar A, Nasiriany S, Wen B, et al. MimicGen: A data generation system for scalable robot learning using human demonstrations[C]//Conference on Robot Learning. PMLR, 2023, 229.

\bibitem{ref7}
Wang Y, Xian Z, Chen F, et al. RoboGen: Towards unleashing infinite data for automated robot learning via generative simulation[J]. arXiv preprint arXiv:2311.01455, 2023.

\bibitem{ref8}
Tobin J, Fong R, Ray A, et al. Domain randomization for transferring deep neural networks from simulation to the real world[C]//2017 IEEE/RSJ International Conference on Intelligent Robots and Systems. 2017: 23-30.

\bibitem{ref9}
Peng X B, Andrychowicz M, Zaremba W, et al. Sim-to-real transfer of robotic control with dynamics randomization[C]//2018 IEEE International Conference on Robotics and Automation. 2018: 3803-3810.

\bibitem{ref10}
Liang J, Huang W, Xia F, et al. Code as Policies: Language model programs for embodied control[C]//2023 IEEE International Conference on Robotics and Automation. 2023: 9493-9500.

\bibitem{ref11}
Liu S, Zeng Z, Ren T, et al. Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection[C]//European Conference on Computer Vision. 2024.

\bibitem{ref12}
Kirillov A, Mintun E, Ravi N, et al. Segment Anything[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2023: 4015-4026.

\bibitem{ref13}
Mildenhall B, Srinivasan P P, Tancik M, et al. NeRF: Representing scenes as neural radiance fields for view synthesis[C]//European Conference on Computer Vision. 2020: 405-421.

\bibitem{ref14}
Kerbl B, Kopanas G, Leimkühler T, et al. 3D Gaussian Splatting for real-time radiance field rendering[J]. ACM Transactions on Graphics, 2023, 42(4): 1-14.

\bibitem{ref15}
Nasiriany S, Maddukuri A, Zhang L, et al. RoboCasa: Large-scale simulation of everyday tasks for generalist robots[C]//Robotics: Science and Systems. 2024.

\bibitem{ref16}
Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention[C]//Proceedings of the 29th Symposium on Operating Systems Principles. 2023: 611-626.
```
