# 当前 RDC 裁剪实现说明

## 1. 文档范围与代码基线

本文依据当前 `hrk/support_rdc_trimming` 分支源代码编写，基线 HEAD 为 `71922db50`，主要实现来自：

| 提交 | 功能 |
| --- | --- |
| `9b9a7a3d029ad3134e52870ac8ca5b3e274378f4` | `support single action trimming`：单 Action 快照和独立 RDC 导出 |
| `a76af23c7baf4ae9401344e45a0bc30bd0a725ca` | `support multi actions trimming`：连续 Draw 范围快照和导出 |

这里的裁剪是已经落地的实验性功能，当前由 Vulkan 本地回放驱动实现。本文说明静态代码中的实际行为，不表示所有 Vulkan 扩展组合均已通过运行验证。

## 2. 核心原理

裁剪流程将目标 Action 之前的执行结果转化为资源初始内容，保留执行目标所需的资源创建记录、状态设置和命令，再写入新的 RDC。

```text
原始 RDC
  │
  ├─ 加载结构化 Chunk、资源创建信息、Action 树及资源使用信息
  │
  ├─ 回放至首个目标 Action 执行前
  │    ├─ 保存 VulkanRenderState
  │    ├─ 保存 Descriptor 状态
  │    └─ 读回 Buffer / Image 内容与 ImageState
  │
  ├─ 选择目标 Action 的物理 Chunk
  ├─ 筛选命令、资源初始化记录及递归依赖
  ├─ 修补 Render Pass、Framebuffer、Pipeline 和队列提交
  │
  └─ 新 RDC
       ├─ 必要资源的创建与初始化记录
       ├─ 裁剪起点的资源快照
       ├─ 新的 InitialContentsList / CaptureBegin
       └─ 目标命令及其必要的执行环境
```

例如，原帧中 Draw A、B 先写入纹理，Draw C 再读取该纹理。只导出 C 时，A、B 的物理绘制命令会被移除；C 之前的纹理内容通过快照带入新文件。C 的回放仍需要自身的 Pipeline、Descriptor、附件以及命令 Buffer 等记录。

因此，“单 Action RDC”仍包含多条 API 调用。裁剪粒度是物理 Action 和依赖命令，不是只保留一个序列化 Chunk，也不是对原文件按字节截断。

## 3. 入口与调用链

### 3.1 GUI 入口

`EventBrowser::events_contextMenu()` 提供：

- `Export Action as RDC...`：导出单 Action。
- `Export Draw Range as RDC...`：选择多个符合条件的 Draw 后导出连续范围。

Event Browser 使用 `ExtendedSelection`。GUI 收集选中的直接 Draw / MeshDispatch，排除 `MultiAction` 和 `Indirect`，去重后按 EID 排序。

选择超过一个 Draw 时，排序后的第一个、最后一个 EID 构成范围。右键点击已有选择之外的 Action 时，会清除收集到的旧范围，按当前点击行处理，避免导出旧选择。

菜单仅针对 Vulkan 启用上述功能，但菜单启用并不代表已经通过后端所有兼容性检查。

### 3.2 Controller 与驱动

```text
EventBrowser
  └─ Replay().AsyncInvoke(...)                 回放线程
       ├─ IReplayController::SaveSingleActionCapture(eid, path)
       │    └─ VulkanReplay::CreateSingleActionCapture(...)
       │         ├─ BuildSingleActionSnapshot(...)
       │         └─ WriteSingleActionCapture(...)
       │
       └─ IReplayController::SaveActionRangeCapture(first, last, path)
            └─ VulkanReplay::CreateActionRangeCapture(...)
                 ├─ BuildActionRangeSnapshot(...)
                 └─ WriteSingleActionCapture(...)
```

Controller 检查回放线程、路径和 Action 参数。驱动调用返回后，Controller 用 `SetFrameEvent(m_EventID, true)` 恢复原先选中的事件及输出，因为导出过程会移动回放位置。

`IReplayDriver` 为这些方法提供默认的“不支持”实现，Vulkan 驱动覆盖它们。它们没有加入远程驱动接口，当前应通过本地 Vulkan 回放使用。

### 3.3 结构化数据准备

`ReplayController::PostCreateInit()` 对本地 Vulkan 开启 `storeStructuredBuffers`。结构化 Chunk 中的 Buffer 类型字段可能只记录 Buffer 表索引，重写时必须拥有对应的原始字节。

`HasStructuredBufferPayloads()` 会检查被保留 Chunk 引用的字节数据是否存在。缺失时导出报错并提示重新加载 Vulkan capture，而不是写出缺少负载的文件。

## 4. 快照数据结构

这些结构定义在 `vk_replay.h` 中。

| 结构 | 主要内容 | 用途 |
| --- | --- | --- |
| `SingleActionSnapshot` | 首尾 EID、首尾 Subpass、起点状态、选中事件、各 Action 状态、资源和 Descriptor 快照 | 单 Action 与范围导出共用容器 |
| `ActionSnapshotResource` | ResourceId、使用类型、Buffer 所需范围、Image 所需子资源、初始内容、ImageState | 跟踪资源需求并打包内容 |
| `ActionSnapshotMemory` | 底层 DeviceMemory ID 和完整分配大小的字节数组 | 保存 Buffer 所属内存的初始内容 |
| `ActionSnapshotDescriptors` | Descriptor Set ID、slots、inlineData | 重建起点 Descriptor 内容 |
| `ActionSnapshotSubresource` | Mip、Slice、Sample 与读回字节 | Image 初始内容打包前的中间数据 |

`SingleActionSnapshot` 的名称保留了单 Action 实现时期的命名，但当前也承载多个 Draw 的范围快照。

## 5. 单 Action 裁剪

### 5.1 目标检查

`CreateSingleActionCapture()` 接受直接的 Draw、MeshDispatch、Dispatch、Copy、Resolve、Clear Action。实际写入器排除 `Indirect` 和 `MultiAction`。

Draw 要求处于有效的 Render Pass / Dynamic Rendering 中；非 Draw Action 当前要求位于 Render Pass 外。Controller 的前置检查与驱动的最终检查并不完全相同，应以驱动返回结果为准。

### 5.2 取得执行前状态

`BuildSingleActionSnapshot()` 执行：

```cpp
m_pDriver->ReplayLog(0, eventId, eReplay_WithoutDraw);
```

随后保存 `m_RenderState`、Subpass 和 Action 对应的 APIEvent。这里必须存在目标 Action 对应的物理 Chunk，否则无法进行重写。

快照取自目标 Action 执行前，避免将目标 Action 已修改的输出当作输入初始内容。

### 5.3 Descriptor 使用分析

普通 Descriptor 使用通过 `GetDescriptorAccess()` 等信息分析。对于 Draw / MeshDispatch / Dispatch，单 Action 路径还会尝试 `FetchShaderFeedback()`，识别动态索引 Descriptor 数组实际访问的元素。

Shader feedback 可能执行目标 Action，因此获取反馈后会再次回放到目标执行前，再读取资源快照。

处理步骤包括：

1. 排除静态未使用的 Descriptor，并区分 graphics / compute shader stage。
2. 记录是否使用 Push Constants。
3. 复制相关 Descriptor Set 的 slots 和 inline data。
4. 清空不需要的 slot 中的资源与 sampler 引用。
5. 动态反馈无效时，保守保留数组 binding 的元素，避免静态反射无法确定索引造成遗漏。

这里不能理解为总能获得精确的动态资源访问集合，代码包含保守回退策略。

### 5.4 资源选择

资源来源包括目标事件的 `m_ResourceUses`、保留 Descriptor 引用的资源，以及显式加入的 Framebuffer 附件。

Descriptor 引用 ImageView / BufferView 时，会关联到实际 Image / Buffer。Shader 资源使用还会结合已保留 Descriptor 资源进行筛选。

Framebuffer 附件被显式加入，是为了在某些扩展路径缺少 usage 信息时仍保留输出附件快照。输出附件也可能参与 blending、depth、stencil 或部分覆盖，因此其执行前内容同样有意义。

### 5.5 Buffer 快照

单 Action 路径读回整个被选 Buffer，然后按 `buffer.memoryOffset` 写入所属 DeviceMemory 的快照。

- 共享同一 DeviceMemory 的 Buffer 共用一份内存快照。
- 内存快照按 `wholeMemBufSize` 分配，初始清零。
- 只把被读回 Buffer 的字节填入对应区间。
- 检查 Buffer 与 backing memory 的范围关系及读回长度。

因此，即使只使用较小 Buffer，较大的底层内存分配仍可能占用大量快照空间。裁剪不会重新设计资源内存绑定，也不保证生成文件一定小于原文件。

快照总量上限由 `Vulkan.ActionExport.MaxSnapshotMiB` 控制，默认 2048 MiB，最小有效值为 1 MiB。可在 Settings → Core → Config Editor 中修改。当前单 Action、范围估算、资源读回和图像打包检查统一使用该配置。超过上限的错误表示导出器主动拒绝，并不能证明设备实际内存分配失败。上限统计初始内容字节量，不是压缩 RDC 大小，也不包含所有临时副本的内存峰值；提高上限后仍可能因实际可用内存不足而失败。

### 5.6 Image 快照与打包

单 Action 路径通常读回选中 Image 的全部 Mip、Array Layer 和 MSAA Sample，并保存 ImageState。

`PackImageInitialContents()` 将读回结果转换为 Vulkan 初始内容恢复所需排列：Array Layer → Sample → Mip。MSAA Sample 按展开的层排列处理，Depth/Stencil 数据使用相应格式大小与对齐规则，压缩纹理也需要按格式计算对齐。

单采样 D16S8、D24S8、D32S8 的 `GetTextureData()` 结果是逐像素交错的 Depth/Stencil，而 Vulkan 原生初始内容恢复要求 Depth 平面后接按 4 字节对齐的 Stencil 平面。当前通过 `AppendDepthStencilInitialContents()` 拆分两个平面，并在 D24 深度字的高 8 位移除交错的 Stencil 值。旧裁剪实现误以为读回结果已经分平面，直接复制会损坏恢复内容；该修复同时作用于单 Action 和范围导出，不涉及纯深度格式或多采样的交错恢复路径。

ImageState 查询锁在调用 `GetTextureData()` 前释放，因为后者会再次查询和锁定 ImageState，避免同一回放线程重复获取非递归锁。

## 6. 多 Action / 连续 Draw 范围裁剪

### 6.1 范围语义

`SaveActionRangeCapture(firstEventId, lastEventId, path)` 表示连续 Draw 范围。它不是任意离散 Action 集合。

例如选择 EID 100 和 160，而中间存在 Draw 120、140，输出包含 100、120、140、160。GUI 选择三个以上 Draw 也仍然使用首尾 EID 定义范围。

范围中会收集直接 Draw / MeshDispatch。中间的 Copy、Clear 等非 Draw 物理 Action 不会作为范围目标保留；状态变化、必要边界和范围内同步则由写入器按规则保留。因此不能将该 API 当作“保留区间内所有类型 API 操作”的通用裁剪器。

### 6.2 范围检查

`BuildActionRangeSnapshot()` 从首 Action 沿 Action 链遍历到末 Action：

- 首尾必须构成有序 Draw 范围。
- 不允许跨 Render Pass 实例边界。
- 允许中间的 NextSubpass，因为它同时具有 BeginPass / EndPass 标志。
- 范围中出现间接或 MultiAction Draw 时拒绝。
- 当前要求经典 Vulkan Render Pass。
- 所有目标 Draw 的物理 Chunk 必须引用同一个记录命令 Buffer。

首尾 EID 相同时，Vulkan 驱动回退到单 Action 路径；但公共范围 API 的端点前置检查仍要求 Draw / MeshDispatch。单 Dispatch 应调用单 Action API。

### 6.3 起点回放与各 Draw 状态

首先调用：

```cpp
BuildSingleActionSnapshot(firstEventId, snapshot, false, false);
```

最后两个参数关闭即时内容读回和 shader feedback。先取得范围起点状态，再分析整个范围的资源需求，最后统一读取资源内容。

代码从首目标 Chunk 到末目标 Chunk 扫描结构化命令，跟踪 Subpass、graphics Pipeline、Descriptor Set 和 Shader Object 绑定等，生成 `actionStates`。

范围路径不会逐 Draw 重新执行 shader feedback；它复用加载原 RDC 时生成的 `m_ResourceUses`。各 Draw 的完整状态变化仍由保留的原始命令流重放；`actionStates` 主要服务于资源需求、Pipeline 与 Subpass 重写分析。

### 6.4 范围资源合并

收集所有目标 Draw 的 usage，合并所需资源及 Descriptor Set。Descriptor slots 根据整个范围的使用集合筛选，sampler-only 描述符保守保留。

资源统一在首 Draw 执行前读取。范围中后续 Draw 对资源的写入由新 RDC 中保留的 Draw 重新执行，而不是为每个 Draw 保存一份输出快照。

### 6.5 减少 GPU 读回的优化

范围导出按保留的附件 View 和 Descriptor View 计算所需 Image 子资源。符合条件的 Image 只读回这些 Mip / Layer / Sample，其余子资源在打包时用零内容补齐。

这主要减少 GPU 读回，并不把 Image 创建尺寸、Mip 数或层数缩小。

Buffer 会从 Descriptor / BufferView 计算所需字节范围。只有被判断为 shader-only 使用且没有动态偏移 Descriptor 引用的 Buffer 才采用这些局部范围；涉及顶点、索引等其他 usage 的 Buffer 保守读回完整内容。DeviceMemory 快照仍按完整分配大小保存。

Dynamic UBO / SSBO 的有效地址是 Descriptor slot 的 offset 加绑定时的 dynamic offset。范围状态重建暂未逐 Draw 跟踪这些偏移，因此当前对任何被动态 Descriptor 引用的 Buffer 都回退为完整读回，即使它还被静态 Descriptor 引用。旧实现仅保存 slot.offset/range，会把真正读取的非零动态偏移区域留成零；EID 3796–6182 的样本已确认存在此错误。修复保留正确的原始偏移绑定，并补齐内容，不改变 shader 或深度测试。复杂扩展和地址间接访问等组合仍需专项验证。

## 7. 公共写入器的处理细节

### 7.1 区分物理 Action 与关联 APIEvent

一个 Action 的 `events` 可能包含此前的状态设置和 `vkBeginCommandBuffer`。`GatherDiscardedActionChunks()` 只把 `apiEvent.eventId == action.eventId` 的物理 Action Chunk 加入删除集合，避免把目标仍需要的命令 Buffer 开始和状态设置一起删掉。

`HasSharedActionChunk()` 检查目标物理 Chunk 是否还被非目标事件实例引用。若一个记录命令多次执行，无法安全地直接删保留集合时会拒绝导出。

### 7.2 Render Pass 边界

保留首 Draw 所属 Pass 的 Begin 和末 Draw 后的 End，以及目标范围之间的 NextSubpass。

首目标 Subpass 之前的 NextSubpass 不再需要：新的合成 Render Pass 从首目标 Subpass 开始。末目标之后的子通道也不会整体保留。

### 7.3 命令 Buffer 与 QueueSubmit

写入器查找匹配的 `vkBeginCommandBuffer`、`vkEndCommandBuffer` 和 baked command buffer。若目标处于 secondary command buffer，会向上追踪 `vkCmdExecuteCommands` 和父命令 Buffer，最终定位 QueueSubmit；追踪循环最多 32 次。

提交修补支持 `vkQueueSubmit` 和 `vkQueueSubmit2`：

- 只保留执行目标的 submit entry 和命令 Buffer。
- 移除原提交中的 wait/signal semaphore 数组及数量。
- 清空 fence 引用。
- 父级 ExecuteCommands 只保留相关的子命令 Buffer。

新文件通过起点快照承接原执行历史，因此不保留原跨提交同步拓扑。

### 7.4 状态命令筛选

首 Draw 前的部分状态命令从后向前分析，保留贡献当前状态的写入：

- 顶点 Buffer 绑定：根据动态顶点属性或 Pipeline 顶点输入确定所需 binding。
- 索引 Buffer 绑定：Indexed Draw 保留对应绑定。
- Push Constants：按 PipelineLayout 声明范围和 stage 跟踪需要的字节。
- Shader Object 绑定：按需要的 shader stage 保留相关设置。

Viewport / Scissor 另行从末目标向前分析，覆盖单 Action 和多 Action 裁剪。每遇到一个保留 Action，重新开始覆盖分析；只删除在该 Action 前被后续设置完全覆盖的命令。按 `firstViewport/firstScissor` 和数量逐索引跟踪，因此部分覆盖仍保留整条原命令，不会误删尚需的其他索引。

同时支持 `vkCmdSetViewportWithCount` / `vkCmdSetScissorWithCount`，其数量设置也必须被后续命令覆盖。普通版本与 WithCount 版本交错时保守地停止跨版本去重；Pipeline 绑定、ExecuteCommands 和命令 Buffer 记录边界也会重置分析。此优化只处理目标记录命令 Buffer，不精简父命令 Buffer 的状态，也不拆分部分冗余的数组命令。它是在上述两个初始功能提交之后加入的。

部分 Pipeline / Descriptor Set 绑定根据目标使用集合过滤。其他状态命令并非全部进行最小化分析，因此输出不保证达到理论最小 Chunk 数。

首目标前的 Barrier、Set/Reset/Wait Event 和 CoherentMapWrite 等同步/历史写入会被过滤。首末目标 Chunk 之间先保留需要的状态和同步，但未选中的物理 Action Chunk 仍会删除。

### 7.5 资源依赖闭包

依赖集合由初始内容 ID、Buffer / Image、Descriptor Set 与引用资源、Pipeline、Render Pass、Framebuffer、附件 View 和保留命令中的 ResourceId 构成。

随后反复加入 `ResourceDescription.parentResources`，扫描资源的 `initialisationChunks` 中嵌入的 ResourceId，直到依赖集合不再扩展。只保留这个集合所需的初始化记录。

这是资源级和结构化引用级的依赖分析，不是完整 shader 数据流分析。

## 8. Render Pass、附件和布局修补

### 8.1 经典 Render Pass

生成新的 RenderPass / Framebuffer ResourceId，保留 `firstSubpass..lastSubpass`，将子通道重新编号为从 0 开始。

合成 RenderPass 必须先于引用它的 Pipeline / Framebuffer 创建。原 Pipeline 可能使用较早创建的兼容 RenderPass，而当前 Framebuffer 所属 RenderPass 后创建；修改引用后直接沿用源顺序会使 Pipeline 引用尚未创建的句柄。写入器通过 `ensureSyntheticRenderPass()` 在首次消费者之前写入合成 RenderPass，并在原创建位置去重。此修复是在 EID 6182 样本的 Validation 日志取证后加入的，超出上述两个初始功能提交。

修补内容包括：

- 相关 graphics Pipeline 的 RenderPass 引用和 Subpass 编号。
- Framebuffer 的 RenderPass 引用。
- CmdBeginRenderPass 的 RenderPass / Framebuffer。
- 必要的命令 Buffer inheritance 信息。
- Subpass dependency；范围外端点转换为 `VK_SUBPASS_EXTERNAL`。
- 外部化的 view-local dependency 移除相应 view-local 语义和 view offset。
- 旧版 multiview 数组、CreateInfo2 的 correlated view masks、input attachment aspect references。

Framebuffer 附件集合仍沿用相关创建信息，不等于对附件数组进行全面最小化。

### 8.2 Load 操作

`PatchAttachmentLoadOps()` 递归把 `loadOp` / `stencilLoadOp` 改成 `VK_ATTACHMENT_LOAD_OP_LOAD`，经典 Render Pass 中将 `UNDEFINED` 初始布局改为 `GENERAL`。

原因是附件已经含有裁剪起点的快照结果，再执行原始 Clear / DONT_CARE Load 会覆盖这份内容。

代码没有相应地统一将 `storeOp` / `stencilStoreOp` 改为 STORE。因此结束 Pass 后的附件保存语义仍需要结合原始 store 操作理解。

### 8.3 Dynamic Rendering

单 Draw 路径可处理普通 Dynamic Rendering，修补 CmdBeginRendering 中附件 load 操作。Suspending / Resuming Dynamic Rendering 被显式拒绝。

多个 Draw 的范围路径当前要求经典 Render Pass，不能据单 Draw 的支持推导 Dynamic Rendering 范围也受支持。

### 8.4 快照 ImageState

经典 Render Pass 下，写入器将快照附件的布局与合成 Pass 初始布局对齐，分别处理 Color、Depth、Stencil。

`Serialise_BeginCaptureFrameFromSnapshot()` 对复制的 ImageState 调用 `BeginCapture()`，然后把全部子资源标记为 `eFrameRef_ReadBeforeWrite`。这使初始化恢复逻辑在后续完整回放中恢复起点快照，避免沿用原帧的引用标记而跳过必要恢复。

Buffer 的 DeviceMemory 引用表也必须匹配裁剪后的起点。共用写入器 `WriteSingleActionCapture()` 会移除原始 `DeviceMemoryRefs` Chunk，并为每个有字节快照的内存分配写入从偏移 0 开始的 `eFrameRef_ReadBeforeWrite`；非快照内存仍保留原有引用区间。原始帧可能将某些范围标为 `CompleteWrite`，因为后续 CPU/GPU 写入会覆盖它们；裁剪删除这些写入后若保留该标记，初始化策略可能清零已经正确保存的快照。重建为 `ReadBeforeWrite` 保证首次加载和重复回放均复制起点内容，代价是较保守的整块内存复制。EID 6182 的运行时取证已确认旧表会将四个光照输入 Buffer 清零，详见 [单 Draw 光照取证](rdc_single_6182_lighting_investigation.md)。

## 9. 新 RDC 的序列化与保存

输出先写入 `<输出路径>.action_crop.tmp`，新文件使用当前机器标识，不携带原缩略图，时间基准设为 0、频率为 1.0。

创建的 section 是 `FrameCapture`，使用 **LZ4Compressed**，版本沿用源结构化文件。当前写入器没有像一般 Convert 路径那样复制原文件所有附加 section，因此不应期待原缩略图、注释和其他附加信息全部保留。

写入顺序大致为：

```text
必要资源初始化记录
→ DeviceMemory 初始内容
→ Descriptor Set 初始内容
→ Image 初始内容
→ 新 InitialContentsList
→ 保留的 CaptureScope 等记录
→ 新 CaptureBegin（快照 ImageState）
→ 筛选并修补后的帧命令流
```

`BorrowedStructuredFile` 持有复制的 Chunk，但借用源文件 Buffer 表。析构时清空借用表，避免释放源文件仍拥有的字节。

结构变化后的 Chunk 把 `metadata.length` 置为 0，`WriteStructuredFile()` 在 scratch writer 中重新计算长度。CaptureBegin 的可变长度数据也先在内存中完整序列化，再追加到压缩 section，避免在不可回退的压缩流上修改长度头。

完成后调用 `FileIO::Move(tempPath, path, true)` 移动至目标路径，允许替换目标。失败时清理临时文件；若文件已移动但随后结构验证失败，则删除已生成的目标文件。

自动验证只会重新打开 RDC、检查容器是否可读及 `FrameCapture` 是否存在。它没有再次创建完整 Vulkan 回放，也没有比较裁剪前后的输出图像。

## 10. 使用方式

### 10.1 GUI：单 Action

1. 使用包含这两个提交的 RenderDoc 构建，在本机打开可回放的 Vulkan RDC。
2. 在 Event Browser 中定位直接 Draw / MeshDispatch / Dispatch / Copy / Resolve / Clear。
3. 右键目标行，选择 `Export Action as RDC...`。
4. 选择输出路径。默认文件名为 `<原文件名>_eid<EID>.rdc`；缺少 `.rdc` 后缀时自动补齐。
5. 导出成功后重新打开输出 RDC，确认目标 Action、Pipeline 状态、输入和输出。

### 10.2 GUI：多个 Draw

1. 在 Event Browser 中通过 Ctrl 或 Shift 选择同一经典 Render Pass、同一记录命令 Buffer 中的多个直接 Draw。
2. 在选择范围内的目标 Draw 上右键，选择 `Export Draw Range as RDC...`。
3. 默认文件名为 `<原文件名>_eid<首EID>-<末EID>.rdc`。
4. 导出包含首尾之间全部直接 Draw，可跨同一 Pass 内的子通道。
5. 打开新文件逐 Draw 核对。新文件 EID 由重写后的事件流生成，应重新定位事件，不应假设保留原 EID。

### 10.3 C++ API

以下代码放在有效的本地 Vulkan replay controller 所在回放线程执行：

```cpp
ResultDetails single = controller->SaveSingleActionCapture(100, "C:/captures/draw100.rdc");
ResultDetails range = controller->SaveActionRangeCapture(100, 160, "C:/captures/draw100_160.rdc");

if(!range.OK())
{
  // 使用 range.Message() 显示驱动返回的具体失败原因。
}
```

GUI/扩展调用应遵循现有的 `Replay().AsyncInvoke(...)` 方式，不应直接在 UI 线程调用 Controller。

### 10.4 Python API

若构建中已经重新生成并加载包含新方法的 Python binding，可以在打开本地 Vulkan RDC 所得到的 replay controller 上调用：

```python
result = controller.SaveSingleActionCapture(100, "C:/captures/draw100.rdc")
if not result.OK():
    raise RuntimeError(result.Message())

result = controller.SaveActionRangeCapture(100, 160, "C:/captures/draw100_160.rdc")
if not result.OK():
    raise RuntimeError(result.Message())
```

该片段省略 capture 打开与 controller 生命周期管理。旧版官方模块或未重新生成的 binding 可能没有这些新增方法，需使用本分支对应构建。当前没有新增专门的 renderdoccmd 裁剪命令。

## 11. 当前限制与边界

| 项目 | 当前行为 |
| --- | --- |
| API / 回放环境 | Vulkan 本地回放；其他驱动默认不支持，远程路径未接入 |
| 单 Action 类型 | 直接 Draw、MeshDispatch、Dispatch、Copy、Resolve、Clear，仍需满足后端条件 |
| 多 Action 类型 | 连续直接 Draw / MeshDispatch 范围，不支持任意离散操作集合 |
| Indirect / MultiAction | 不支持；范围内出现也会拒绝 |
| 范围 Pass | 同一个经典 Render Pass，可跨其内部子通道；不能跨 Pass 实例 |
| 命令 Buffer | 目标物理命令要求同一记录命令 Buffer；可追踪必要父级 ExecuteCommands 链 |
| 非 Draw 单 Action | 当前要求位于 Render Pass 外 |
| Dynamic Rendering | 单 Draw 普通路径可处理；范围不支持，Suspending / Resuming 不支持 |
| Imageless Framebuffer | 经典 Draw 写入路径显式拒绝 |
| Acceleration Structure | 所需资源包含加速结构时拒绝；不能据 Dispatch 标志推导通用光追导出支持 |
| Sparse / External 资源 | 拒绝所需稀疏资源、外部 Buffer / Image |
| Planar Image | 多平面图像快照不支持 |
| 资源信息 | 要求可追踪的内存绑定、有效结构化 Chunk 和 Buffer 字节负载 |
| 共享物理 Chunk | 同一目标 Chunk 关联非目标执行实例时拒绝 |
| 快照空间 | 默认 2048 MiB，可通过 `Vulkan.ActionExport.MaxSnapshotMiB` 调整；包含整块 backing memory，不等于最终 RDC 文件大小上限 |
| 文件大小 | 不保证一定缩小；整块内存、完整图像打包和保守依赖可能占较大空间 |
| 自动验证 | 检查 RDC 容器和 FrameCapture section，不验证完整回放与视觉一致性 |
| 附加信息 | 新建容器和 FrameCapture，未完整复制原 RDC 附加 section |

此外，范围状态和资源需求通过现有 usage 信息与有限的结构化命令分析得到。复杂扩展、资源别名、GPU 地址引用、Descriptor 动态偏移等组合仍需专项验证。范围中非 Draw 物理操作被删掉，如果这些操作对后续 Draw 有必要影响，单靠范围起点快照未必足以重现结果。

## 12. LOADDONTCARE 输出现象

`LOADDONTCARE` 图案来自 RenderDoc 的 `DiscardType::RenderPassLoad`。`ApplyRPLoadDiscards()` 在原附件 load 操作为 DONT_CARE 时主动填入图案，帮助展示未定义内容。

单 Action 快照读取目标 Draw 执行前的附件，所以原始回放已经填入的图案可能被保存到初始内容。新 Render Pass 改成 LOAD 后会保留这些字节，未被目标 Draw 覆盖的区域仍可能显示图案。

Inputs 正常只说明输入资源能被查看，不能证明顶点处理、光栅化、深度/模板测试、颜色写入和附件选择全部正确。

如果原始同一个 Draw 输出正常，而裁剪后整张输出都是图案，应比较：

1. 原始 Draw 执行前的同一附件。
2. 裁剪后 Draw 执行前的同一附件。
3. 裁剪后 Draw 执行后的同一附件。

同时在 `FillWithDiscardPattern(..., DiscardType::RenderPassLoad, ...)` 设断点：新文件再次触发填充时检查实际 RenderPass 的 loadOp、资源引用和修补生效情况；未再次触发时检查图案是否来自快照，以及目标 Draw 为什么没有覆盖它。

还应核对 Viewport、Scissor、顶点/索引绑定、Push Constants、Descriptor offset、Cull、Depth/Stencil、颜色写掩码、Subpass、附件 Mip/Layer 和 MSAA Resolve 时点。

`storeOp=DONT_CARE` 对应 `STOREDONTCARE`，应与 Load 图案区分。没有具体 RDC 和回放证据时，上述是排查路径，不是对某个样本故障的已确认根因。

## 13. 建议验证方法

对导出结果至少进行以下人工验证：

- 新文件可正常打开并完成本地 Vulkan 回放。
- Action 数量符合单 Action 或连续 Draw 范围语义。
- Pipeline、Descriptor、顶点/索引 Buffer、Push Constants、Viewport/Scissor 与原目标一致。
- 在同一输出附件、Mip、Layer、Sample 和对应执行时点比较原始与裁剪结果。
- 重复切换事件并完整回放，确认快照能恢复，结果不依赖上一次回放。
- 分别测试普通 Draw、Indexed Draw、跨 Subpass 范围、MSAA、Depth/Stencil 和非 Draw 单 Action。

导出成功弹窗只能证明写入器返回成功，不能替代这些结果检查。

## 14. 源码索引

以下链接相对本文所在的 `docs` 目录，可直接在仓库中打开；函数名称用于抵御行号随修改变化。

| 文件 | 重点函数 / 内容 |
| --- | --- |
| [EventBrowser.cpp](../qrenderdoc/Windows/EventBrowser.cpp) | `events_contextMenu()`、多选、菜单、保存路径和异步调用 |
| [renderdoc_replay.h](../renderdoc/api/replay/renderdoc_replay.h) | `SaveSingleActionCapture()`、`SaveActionRangeCapture()` 公共 API |
| [replay_controller.cpp](../renderdoc/replay/replay_controller.cpp) | 参数检查、导出后恢复事件、结构化 Buffer 保留 |
| [replay_driver.h](../renderdoc/replay/replay_driver.h) | 默认不支持实现与本地驱动接口 |
| [vk_replay.h](../renderdoc/driver/vulkan/vk_replay.h) | 快照结构定义 |
| [vk_replay.cpp](../renderdoc/driver/vulkan/vk_replay.cpp) | BuildSingleActionSnapshot、BuildActionRangeSnapshot、CaptureActionSnapshotResources、PackImageInitialContents、WriteSingleActionCapture 及修补辅助函数 |
| [vk_core.cpp](../renderdoc/driver/vulkan/vk_core.cpp) | ReplayLog、Serialise_BeginCaptureFrameFromSnapshot |
| [vk_initstate.cpp](../renderdoc/driver/vulkan/vk_initstate.cpp) | Serialise_InitialStateFromBytes、Descriptor / InitialContentsList 序列化及恢复 |
| [vk_info.h](../renderdoc/driver/vulkan/vk_info.h) | 创建信息及 Buffer 内存绑定信息 |
| [vk_cmd_funcs.cpp](../renderdoc/driver/vulkan/wrappers/vk_cmd_funcs.cpp) | Render Pass 回放、ApplyRPLoadDiscards、ApplyRPStoreDiscards |
| [serialiser.cpp](../renderdoc/serialise/serialiser.cpp) | WriteStructuredFile、修改后 Chunk 的长度重建 |
| [replay_driver.cpp](../renderdoc/replay/replay_driver.cpp) | GetDiscardPattern 图案数据 |
