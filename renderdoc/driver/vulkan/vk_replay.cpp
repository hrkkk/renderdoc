/******************************************************************************
 * The MIT License (MIT)
 *
 * Copyright (c) 2015-2026 Baldur Karlsson
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 ******************************************************************************/

#include "vk_replay.h"
#include <ctype.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include "core/settings.h"
#include "data/glsl_shaders.h"
#include "driver/ihv/amd/amd_rgp.h"
#include "driver/shaders/spirv/glslang_compile.h"
#include "maths/formatpacking.h"
#include "maths/matrix.h"
#include "os/os_specific.h"
#include "replay/dummy_driver.h"
#include "serialise/rdcfile.h"
#include "strings/string_utils.h"
#include "vk_core.h"

#include "vk_debug.h"
#include "vk_resources.h"
#include "vk_shader_cache.h"

#define VULKAN 1
#include "data/glsl/glsl_ubos_cpp.h"

RDOC_EXTERN_CONFIG(bool, Vulkan_Debug_SingleSubmitFlushing);

RDOC_CONFIG(uint32_t, Vulkan_ActionExport_MaxSnapshotMiB, 2048,
            "Maximum initial-contents snapshot size for Vulkan action export, in MiB. Includes "
            "whole backing-memory allocations and packed images, not compressed RDC size. "
            "Minimum 1 MiB; temporary copies can require additional memory.");

static const char *SPIRVDisassemblyTarget = "SPIR-V (RenderDoc)";
static const char *AMDShaderInfoTarget = "AMD_shader_info";
static const char *KHRExecutablePropertiesTarget = "KHR_pipeline_executable_properties";

namespace
{
uint64_t ActionSnapshotByteLimit()
{
  const uint64_t mib = 1024ULL * 1024ULL;
  const uint64_t limitMiB = RDCMAX(1U, Vulkan_ActionExport_MaxSnapshotMiB());
  // Snapshot byte arrays use size_t, including in 32-bit replay builds.
  return RDCMIN(limitMiB, uint64_t(~size_t(0)) / mib) * mib;
}

RDResult ActionSnapshotLimitExceeded(const char *contents, uint64_t byteLimit)
{
  return RDResult(ResultCode::OutOfMemory,
                  StringFormat::Fmt("%s exceeded the action exporter limit of %llu MiB; adjust "
                                    "Vulkan.ActionExport.MaxSnapshotMiB to raise the limit",
                                    contents, byteLimit / (1024ULL * 1024ULL)));
}

RDResult AppendDepthStencilInitialContents(VkFormat format, size_t pixelCount,
                                          const bytebuf &readback, bytebuf &contents)
{
  size_t pixelStride = 4;
  size_t depthStride = 4;
  size_t stencilByte = 3;
  if(format == VK_FORMAT_D16_UNORM_S8_UINT)
  {
    depthStride = 2;
    stencilByte = 2;
  }
  else if(format == VK_FORMAT_D32_SFLOAT_S8_UINT)
  {
    pixelStride = 8;
    stencilByte = 4;
  }
  else if(format != VK_FORMAT_D24_UNORM_S8_UINT)
  {
    return RDResult(ResultCode::APIUnsupported, "Unsupported depth/stencil snapshot format");
  }

  if(pixelCount > readback.size() / pixelStride)
    return RDResult(ResultCode::DataNotAvailable, "Depth/stencil snapshot readback is incomplete");

  // GetTextureData returns interleaved pixels. Native single-sample initial contents instead
  // contain a depth plane followed by a separately aligned, one-byte-per-pixel stencil plane.
  const size_t depthOffset = AlignUp(contents.size(), size_t(4));
  const size_t stencilOffset = AlignUp(depthOffset + pixelCount * depthStride, size_t(4));
  contents.resize(stencilOffset + pixelCount);
  for(size_t pixel = 0; pixel < pixelCount; ++pixel)
  {
    const byte *src = readback.data() + pixel * pixelStride;
    byte *dst = contents.data() + depthOffset + pixel * depthStride;
    memcpy(dst, src, depthStride);
    if(format == VK_FORMAT_D24_UNORM_S8_UINT)
      dst[3] = 0;    // stencil occupies this byte in the interleaved readback, not the depth plane
    contents[stencilOffset + pixel] = src[stencilByte];
  }

  return ResultCode::Succeeded;
}

struct BorrowedStructuredFile : public SDFile
{
  ~BorrowedStructuredFile()
  {
    // Chunks are duplicated and owned by this file, but opaque structured chunks refer to the
    // source file's buffer table. Do not let SDFile delete those borrowed buffers.
    buffers.clear();
  }
};

void GatherDiscardedActionChunks(const rdcarray<ActionDescription> &actions,
                                 const std::set<uint32_t> &selectedEvents,
                                 std::set<uint32_t> &discarded)
{
  const ActionFlags physicalActions = ActionFlags::Drawcall | ActionFlags::Dispatch |
                                      ActionFlags::MeshDispatch | ActionFlags::Copy |
                                      ActionFlags::Resolve | ActionFlags::Clear |
                                      ActionFlags::BeginPass | ActionFlags::EndPass |
                                      ActionFlags::Present;

  for(const ActionDescription &action : actions)
  {
    if(action.flags & physicalActions)
    {
      for(const APIEvent &event : action.events)
      {
        // ActionDescription::events also contains API calls leading up to the action. In
        // particular the first action in a command buffer can own vkBeginCommandBuffer and state
        // setup events. Only remove the chunk(s) that physically implement this action; deleting
        // every associated event can leave the retained draw recording on an unbegun command
        // buffer.
        if(selectedEvents.find(action.eventId) == selectedEvents.end() &&
           event.eventId == action.eventId &&
           event.chunkIndex != APIEvent::NoChunk)
          discarded.insert(event.chunkIndex);
      }
    }

    GatherDiscardedActionChunks(action.children, selectedEvents, discarded);
  }
}

bool HasSharedActionChunk(const rdcarray<ActionDescription> &actions,
                          const std::set<uint32_t> &selectedEvents,
                          const std::set<uint32_t> &selectedChunks)
{
  for(const ActionDescription &action : actions)
  {
    for(const APIEvent &event : action.events)
    {
      if(selectedEvents.find(event.eventId) == selectedEvents.end() &&
         selectedChunks.find(event.chunkIndex) != selectedChunks.end())
        return true;
    }

    if(HasSharedActionChunk(action.children, selectedEvents, selectedChunks))
      return true;
  }

  return false;
}

bool IsRenderPassBeginChunk(uint32_t chunkID)
{
  return chunkID == (uint32_t)VulkanChunk::vkCmdBeginRenderPass ||
         chunkID == (uint32_t)VulkanChunk::vkCmdBeginRenderPass2 ||
         chunkID == (uint32_t)VulkanChunk::vkCmdBeginRendering;
}

bool IsRenderPassEndChunk(uint32_t chunkID)
{
  return chunkID == (uint32_t)VulkanChunk::vkCmdEndRenderPass ||
         chunkID == (uint32_t)VulkanChunk::vkCmdEndRenderPass2 ||
         chunkID == (uint32_t)VulkanChunk::vkCmdEndRendering;
}

bool GatherRequiredPassBoundaryChunks(const ActionDescription *first,
                                      const ActionDescription *last, const SDFile &source,
                                      std::set<uint32_t> &required)
{
  const ActionDescription *action = first->previous;
  bool foundBegin = false;

  while(action)
  {
    if(action->flags & (ActionFlags::BeginPass | ActionFlags::EndPass))
    {
      if((action->flags & ActionFlags::BeginPass) && !(action->flags & ActionFlags::EndPass))
      {
        for(const APIEvent &event : action->events)
          if(event.chunkIndex != APIEvent::NoChunk && event.chunkIndex < source.chunks.size() &&
             IsRenderPassBeginChunk(source.chunks[event.chunkIndex]->metadata.chunkID))
          {
            required.insert(event.chunkIndex);
            foundBegin = true;
          }
        if(foundBegin)
          break;
      }
    }

    action = action->previous;
  }

  // Keep every vkCmdNextSubpass between the endpoints. The synthetic render pass starts at the
  // first selected subpass, so transitions before the first draw are intentionally omitted.
  action = first != last ? first->next : NULL;
  while(action && action != last)
  {
    if((action->flags & (ActionFlags::BeginPass | ActionFlags::EndPass)) ==
       (ActionFlags::BeginPass | ActionFlags::EndPass))
      for(const APIEvent &event : action->events)
        if(event.eventId == action->eventId && event.chunkIndex != APIEvent::NoChunk &&
           event.chunkIndex < source.chunks.size())
          required.insert(event.chunkIndex);
    action = action->next;
  }

  action = last->next;
  bool foundEnd = false;
  while(action)
  {
    if(action->flags & (ActionFlags::BeginPass | ActionFlags::EndPass))
    {
      if((action->flags & ActionFlags::EndPass) && !(action->flags & ActionFlags::BeginPass))
      {
        for(const APIEvent &event : action->events)
          if(event.chunkIndex != APIEvent::NoChunk && event.chunkIndex < source.chunks.size() &&
             IsRenderPassEndChunk(source.chunks[event.chunkIndex]->metadata.chunkID))
          {
            required.insert(event.chunkIndex);
            foundEnd = true;
          }
        if(foundEnd)
          break;
      }
    }

    action = action->next;
  }

  return foundBegin && foundEnd;
}

bool GatherRequiredCommandBufferChunks(SDFile &source, const std::set<uint32_t> &selectedChunks,
                                       std::set<uint32_t> &required, ResourceId &commandBuffer,
                                       ResourceId &bakedCommandBuffer)
{
  if(selectedChunks.empty())
    return false;

  commandBuffer = ResourceId();
  bakedCommandBuffer = ResourceId();
  size_t firstSelected = source.chunks.size();
  size_t lastSelected = 0;
  for(uint32_t chunkIndex : selectedChunks)
  {
    if(chunkIndex >= source.chunks.size())
      return false;

    SDObject *commandBufferObject = source.chunks[chunkIndex]->FindChild("commandBuffer");
    if(commandBufferObject == NULL)
      continue;

    const ResourceId chunkCommandBuffer = commandBufferObject->AsResourceId();
    if(commandBuffer != ResourceId() && commandBuffer != chunkCommandBuffer)
      return false;

    commandBuffer = chunkCommandBuffer;
    firstSelected = RDCMIN(firstSelected, (size_t)chunkIndex);
    lastSelected = RDCMAX(lastSelected, (size_t)chunkIndex);
  }

  if(commandBuffer == ResourceId() || firstSelected >= source.chunks.size())
    return false;

  bool foundBegin = false;
  for(size_t i = firstSelected; i-- > 0;)
  {
    SDChunk *chunk = source.chunks[i];
    if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkBeginCommandBuffer)
      continue;

    SDObject *chunkCommandBuffer = chunk->FindChild("CommandBuffer");
    if(chunkCommandBuffer && chunkCommandBuffer->AsResourceId() == commandBuffer)
    {
      SDObject *baked = chunk->FindChild("BakedCommandBuffer");
      if(baked)
        bakedCommandBuffer = baked->AsResourceId();
      required.insert((uint32_t)i);
      foundBegin = bakedCommandBuffer != ResourceId();
      break;
    }
  }

  if(!foundBegin)
    return false;

  for(size_t i = lastSelected + 1; i < source.chunks.size(); ++i)
  {
    SDChunk *chunk = source.chunks[i];
    if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkEndCommandBuffer)
      continue;

    SDObject *baked = chunk->FindChild("BakedCommandBuffer");
    if(baked && baked->AsResourceId() == bakedCommandBuffer)
    {
      required.insert((uint32_t)i);
      return true;
    }
  }

  return false;
}

bool GatherCommandBufferRecording(SDFile &source, ResourceId commandBuffer, size_t containedChunk,
                                  std::set<uint32_t> &required, ResourceId &bakedCommandBuffer)
{
  bakedCommandBuffer = ResourceId();
  for(size_t i = containedChunk; i-- > 0;)
  {
    SDChunk *chunk = source.chunks[i];
    if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkBeginCommandBuffer)
      continue;

    SDObject *original = chunk->FindChild("CommandBuffer");
    if(original == NULL || original->AsResourceId() != commandBuffer)
      continue;

    SDObject *baked = chunk->FindChild("BakedCommandBuffer");
    if(baked == NULL || baked->AsResourceId() == ResourceId())
      return false;

    bakedCommandBuffer = baked->AsResourceId();
    required.insert((uint32_t)i);
    break;
  }

  if(bakedCommandBuffer == ResourceId())
    return false;

  for(size_t i = containedChunk + 1; i < source.chunks.size(); ++i)
  {
    SDChunk *chunk = source.chunks[i];
    if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkEndCommandBuffer)
      continue;

    SDObject *baked = chunk->FindChild("BakedCommandBuffer");
    if(baked && baked->AsResourceId() == bakedCommandBuffer)
    {
      required.insert((uint32_t)i);
      return true;
    }
  }

  return false;
}

bool IsQueueSubmitChunk(uint32_t chunkID)
{
  return chunkID == (uint32_t)VulkanChunk::vkQueueSubmit ||
         chunkID == (uint32_t)VulkanChunk::vkQueueSubmit2;
}

bool StructuredObjectReferencesResource(const SDObject *object, ResourceId resource)
{
  if(object->type.basetype == SDBasic::Resource && object->AsResourceId() == resource)
    return true;

  for(size_t i = 0; i < object->NumChildren(); ++i)
    if(StructuredObjectReferencesResource(object->GetChild(i), resource))
      return true;

  return false;
}

void DeleteStructuredArrayContents(SDObject *array)
{
  if(array == NULL)
    return;

  StructuredObjectList contents;
  array->TakeAllChildren(contents);
  for(SDObject *object : contents)
    delete object;
}

// Reduce a queue submission to the one submit entry and one baked command buffer which execute
// the selected action. Snapshot captures don't need the original semaphore/fence dependencies.
bool PatchQueueSubmitForCommandBuffer(SDChunk *chunk, ResourceId bakedCommandBuffer)
{
  if(!IsQueueSubmitChunk(chunk->metadata.chunkID))
    return false;

  SDObject *submits = chunk->FindChild("pSubmits");
  SDObject *submitCount = chunk->FindChild("submitCount");
  if(submits == NULL || submitCount == NULL)
    return false;

  StructuredObjectList originalSubmits;
  submits->TakeAllChildren(originalSubmits);
  SDObject *selectedSubmit = NULL;

  for(SDObject *submit : originalSubmits)
  {
    if(selectedSubmit == NULL && StructuredObjectReferencesResource(submit, bakedCommandBuffer))
      selectedSubmit = submit;
    else
      delete submit;
  }
  originalSubmits.clear();

  if(selectedSubmit == NULL)
    return false;

  submits->AddAndOwnChild(selectedSubmit);
  submitCount->UInt64() = 1;

  if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkQueueSubmit)
  {
    SDObject *commandBuffers = selectedSubmit->FindChild("pCommandBuffers");
    if(commandBuffers == NULL)
      return false;

    StructuredObjectList originalCommandBuffers;
    commandBuffers->TakeAllChildren(originalCommandBuffers);
    SDObject *selectedCommandBuffer = NULL;
    for(SDObject *command : originalCommandBuffers)
    {
      if(selectedCommandBuffer == NULL &&
         StructuredObjectReferencesResource(command, bakedCommandBuffer))
        selectedCommandBuffer = command;
      else
        delete command;
    }
    originalCommandBuffers.clear();

    if(selectedCommandBuffer == NULL)
      return false;

    commandBuffers->AddAndOwnChild(selectedCommandBuffer);
    selectedSubmit->FindChild("commandBufferCount")->UInt64() = 1;

    DeleteStructuredArrayContents(selectedSubmit->FindChild("pWaitSemaphores"));
    DeleteStructuredArrayContents(selectedSubmit->FindChild("pWaitDstStageMask"));
    DeleteStructuredArrayContents(selectedSubmit->FindChild("pSignalSemaphores"));
    selectedSubmit->FindChild("waitSemaphoreCount")->UInt64() = 0;
    selectedSubmit->FindChild("signalSemaphoreCount")->UInt64() = 0;
  }
  else
  {
    SDObject *commandInfos = selectedSubmit->FindChild("pCommandBufferInfos");
    if(commandInfos == NULL)
      return false;

    StructuredObjectList originalCommandInfos;
    commandInfos->TakeAllChildren(originalCommandInfos);
    SDObject *selectedCommandInfo = NULL;
    for(SDObject *command : originalCommandInfos)
    {
      SDObject *commandBuffer = command->FindChild("commandBuffer");
      if(selectedCommandInfo == NULL && commandBuffer &&
         commandBuffer->AsResourceId() == bakedCommandBuffer)
        selectedCommandInfo = command;
      else
        delete command;
    }
    originalCommandInfos.clear();

    if(selectedCommandInfo == NULL)
      return false;

    commandInfos->AddAndOwnChild(selectedCommandInfo);
    selectedSubmit->FindChild("commandBufferInfoCount")->UInt64() = 1;

    DeleteStructuredArrayContents(selectedSubmit->FindChild("pWaitSemaphoreInfos"));
    DeleteStructuredArrayContents(selectedSubmit->FindChild("pSignalSemaphoreInfos"));
    selectedSubmit->FindChild("waitSemaphoreInfoCount")->UInt64() = 0;
    selectedSubmit->FindChild("signalSemaphoreInfoCount")->UInt64() = 0;
  }

  SDObject *fence = chunk->FindChild("fence");
  if(fence)
    fence->data.basic.id = ResourceId();
  chunk->metadata.length = 0;
  return true;
}

bool PatchExecuteCommandsForCommandBuffer(SDChunk *chunk, ResourceId bakedCommandBuffer)
{
  if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkCmdExecuteCommands)
    return false;

  SDObject *commandBuffers = chunk->FindChild("pCommandBuffers");
  SDObject *commandBufferCount = chunk->FindChild("commandBufferCount");
  if(commandBuffers == NULL || commandBufferCount == NULL)
    return false;

  StructuredObjectList originalCommandBuffers;
  commandBuffers->TakeAllChildren(originalCommandBuffers);
  SDObject *selectedCommandBuffer = NULL;
  for(SDObject *command : originalCommandBuffers)
  {
    if(selectedCommandBuffer == NULL &&
       StructuredObjectReferencesResource(command, bakedCommandBuffer))
      selectedCommandBuffer = command;
    else
      delete command;
  }
  originalCommandBuffers.clear();

  if(selectedCommandBuffer == NULL)
    return false;

  commandBuffers->AddAndOwnChild(selectedCommandBuffer);
  commandBufferCount->UInt64() = 1;
  chunk->metadata.length = 0;
  return true;
}

void SetStructuredResourceId(SDObject *object, ResourceId id)
{
  if(object)
    object->data.basic.id = id;
}

bool HasStructuredBufferPayloads(const SDObject *object, const SDFile &file, size_t &missingBuffer)
{
  if(object->type.basetype == SDBasic::Buffer)
  {
    const size_t buffer = (size_t)object->data.basic.u;
    if(buffer >= file.buffers.size() || file.buffers[buffer] == NULL)
    {
      missingBuffer = buffer;
      return false;
    }
  }

  for(size_t i = 0; i < object->NumChildren(); ++i)
  {
    if(!HasStructuredBufferPayloads(object->GetChild(i), file, missingBuffer))
      return false;
  }

  return true;
}

void GatherStructuredResourceIds(const SDObject *object, std::set<ResourceId> &resources)
{
  if(object->type.basetype == SDBasic::Resource)
  {
    const ResourceId id = object->AsResourceId();
    if(id != ResourceId())
      resources.insert(id);
  }

  for(size_t i = 0; i < object->NumChildren(); ++i)
    GatherStructuredResourceIds(object->GetChild(i), resources);
}

ResourceId LastCaptureResourceId(const SDFile &source)
{
  std::set<ResourceId> resources;
  for(const SDChunk *chunk : source.chunks)
    GatherStructuredResourceIds(chunk, resources);
  ResourceId last;
  for(ResourceId id : resources)
    if(!ResourceIDGen::IsReplayOnlyID(id) && last < id)
      last = id;
  return last;
}

SDObject *FindStructuredType(SDObject *object, const rdcinflexiblestr &typeName)
{
  if(object->type.name == typeName)
    return object;

  for(size_t i = 0; i < object->NumChildren(); ++i)
  {
    SDObject *found = FindStructuredType(object->GetChild(i), typeName);
    if(found)
      return found;
  }

  return NULL;
}

void RetainStructuredArrayIndices(SDObject *array, const rdcarray<size_t> &retained)
{
  if(array == NULL)
    return;

  StructuredObjectList original;
  array->TakeAllChildren(original);
  for(size_t index : retained)
  {
    if(index < original.size() && original[index])
    {
      array->AddAndOwnChild(original[index]);
      original[index] = NULL;
    }
  }

  for(SDObject *object : original)
    delete object;
}

// Preserve submission ordering and synchronization metadata. Vulkan replay consumes the wait
// information to synchronize queues, then DoSubmit deliberately omits native semaphore waits.
// In particular, a wait whose producer was cropped out must not become a native unsatisfied wait.
bool PatchQueueSubmitForCommandBuffers(SDChunk *chunk, const std::set<ResourceId> &buffers,
                                      bool retainEmptySubmits)
{
  SDObject *submits = chunk->FindChild("pSubmits");
  SDObject *submitCount = chunk->FindChild("submitCount");
  if(!IsQueueSubmitChunk(chunk->metadata.chunkID) || !submits || !submitCount)
    return false;

  const bool submit2 = chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkQueueSubmit2;
  rdcarray<size_t> selectedSubmits;
  for(size_t s = 0; s < submits->NumChildren(); ++s)
  {
    SDObject *submit = submits->GetChild(s);
    SDObject *commands = submit->FindChild(submit2 ? "pCommandBufferInfos" : "pCommandBuffers");
    SDObject *count = submit->FindChild(submit2 ? "commandBufferInfoCount" : "commandBufferCount");
    if(!commands || !count || count->AsUInt64() != commands->NumChildren())
      return false;
    const size_t originalCount = commands->NumChildren();
    rdcarray<size_t> selected;
    for(size_t c = 0; c < originalCount; ++c)
      for(ResourceId buffer : buffers)
        if(StructuredObjectReferencesResource(commands->GetChild(c), buffer))
        {
          selected.push_back(c);
          break;
        }
    RetainStructuredArrayIndices(commands, selected);
    count->UInt64() = selected.size();
    if(!submit2)
    {
      SDObject *group = FindStructuredType(submit, "VkDeviceGroupSubmitInfo"_lit);
      if(group)
      {
        SDObject *masks = group->FindChild("pCommandBufferDeviceMasks");
        SDObject *maskCount = group->FindChild("commandBufferCount");
        if(!masks || !maskCount || masks->NumChildren() != originalCount)
          return false;
        RetainStructuredArrayIndices(masks, selected);
        maskCount->UInt64() = selected.size();
      }
    }
    // Empty submissions inside the range may carry synchronization without an action.
    if(!selected.empty() || (retainEmptySubmits && originalCount == 0))
      selectedSubmits.push_back(s);
  }
  RetainStructuredArrayIndices(submits, selectedSubmits);
  submitCount->UInt64() = selectedSubmits.size();
  SetStructuredResourceId(chunk->FindChild("fence"), ResourceId());
  chunk->metadata.length = 0;
  return !selectedSubmits.empty();
}

void MaskCorrelatedViewMasks(SDObject *count, SDObject *masks, uint32_t selectedViewMask)
{
  if(count == NULL || masks == NULL)
    return;

  StructuredObjectList original;
  masks->TakeAllChildren(original);
  for(SDObject *mask : original)
  {
    const uint32_t retainedMask = mask->AsUInt32() & selectedViewMask;
    if(retainedMask != 0)
    {
      mask->UInt64() = retainedMask;
      masks->AddAndOwnChild(mask);
    }
    else
    {
      delete mask;
    }
  }
  original.clear();
  count->UInt64() = masks->NumChildren();
}

bool RetainRenderPassSubpassRange(SDChunk *chunk, uint32_t firstSubpass, uint32_t lastSubpass)
{
  SDObject *createInfo = chunk->FindChild("CreateInfo");
  if(createInfo == NULL)
    return false;

  SDObject *subpassCount = createInfo->FindChild("subpassCount");
  SDObject *subpasses = createInfo->FindChild("pSubpasses");
  if(subpassCount == NULL || subpasses == NULL || firstSubpass > lastSubpass ||
     lastSubpass >= subpasses->NumChildren())
    return false;

  StructuredObjectList originalSubpasses;
  subpasses->TakeAllChildren(originalSubpasses);
  for(size_t i = 0; i < originalSubpasses.size(); ++i)
  {
    if(i >= firstSubpass && i <= lastSubpass)
      subpasses->AddAndOwnChild(originalSubpasses[i]);
    else
      delete originalSubpasses[i];
  }
  originalSubpasses.clear();
  subpassCount->UInt64() = lastSubpass - firstSubpass + 1;

  SDObject *dependencyCount = createInfo->FindChild("dependencyCount");
  SDObject *dependencies = createInfo->FindChild("pDependencies");
  rdcarray<size_t> retainedDependencyIndices;
  if(dependencyCount && dependencies)
  {
    StructuredObjectList originalDependencies;
    dependencies->TakeAllChildren(originalDependencies);

    for(size_t dependencyIndex = 0; dependencyIndex < originalDependencies.size(); ++dependencyIndex)
    {
      SDObject *dependency = originalDependencies[dependencyIndex];
      SDObject *srcObject = dependency->FindChild("srcSubpass");
      SDObject *dstObject = dependency->FindChild("dstSubpass");
      if(srcObject == NULL || dstObject == NULL)
      {
        delete dependency;
        continue;
      }

      const uint32_t src = srcObject->AsUInt32();
      const uint32_t dst = dstObject->AsUInt32();
      const bool srcInside = src >= firstSubpass && src <= lastSubpass;
      const bool dstInside = dst >= firstSubpass && dst <= lastSubpass;
      if(srcInside || dstInside)
      {
        if(srcInside)
          srcObject->UInt64() = src - firstSubpass;
        else
          srcObject->UInt64() = VK_SUBPASS_EXTERNAL;

        if(dstInside)
          dstObject->UInt64() = dst - firstSubpass;
        else
          dstObject->UInt64() = VK_SUBPASS_EXTERNAL;

        // A dependency between two views cannot be mapped to an external dependency. The stage
        // and access masks are still useful, but view-local semantics and view offsets no longer
        // apply once the neighbouring subpass is represented by the imported snapshot.
        if(!srcInside || !dstInside)
        {
          SDObject *dependencyFlags = dependency->FindChild("dependencyFlags");
          if(dependencyFlags)
            dependencyFlags->UInt64() =
                dependencyFlags->AsUInt64() & ~(uint64_t)VK_DEPENDENCY_VIEW_LOCAL_BIT;

          SDObject *viewOffset = dependency->FindChild("viewOffset");
          if(viewOffset)
            viewOffset->Int64() = 0;
        }

        dependencies->AddAndOwnChild(dependency);
        retainedDependencyIndices.push_back(dependencyIndex);
      }
      else
      {
        delete dependency;
      }
    }

    originalDependencies.clear();
    dependencyCount->UInt64() = dependencies->NumChildren();
  }

  // Legacy VkRenderPassCreateInfo carries multiview arrays in a pNext structure. Keep these arrays
  // in lockstep with the retained subpass/dependency range, otherwise the render pass is invalid
  // even though the main structure's counts look correct.
  SDObject *multiview =
      FindStructuredType(createInfo, "VkRenderPassMultiviewCreateInfo"_lit);
  uint32_t selectedViewMask = 0;
  if(multiview)
  {
    SDObject *viewMasks = multiview->FindChild("pViewMasks");
    rdcarray<size_t> retainedSubpasses;
    for(uint32_t subpass = firstSubpass; subpass <= lastSubpass; ++subpass)
    {
      retainedSubpasses.push_back(subpass);
      if(viewMasks && subpass < viewMasks->NumChildren())
        selectedViewMask |= viewMasks->GetChild(subpass)->AsUInt32();
    }
    RetainStructuredArrayIndices(viewMasks, retainedSubpasses);
    SDObject *multiviewSubpassCount = multiview->FindChild("subpassCount");
    if(multiviewSubpassCount)
      multiviewSubpassCount->UInt64() = viewMasks ? viewMasks->NumChildren() : 0;

    SDObject *viewOffsets = multiview->FindChild("pViewOffsets");
    RetainStructuredArrayIndices(viewOffsets, retainedDependencyIndices);
    if(viewOffsets && dependencies)
    {
      const size_t count = RDCMIN(viewOffsets->NumChildren(), dependencies->NumChildren());
      for(size_t i = 0; i < count; ++i)
      {
        SDObject *src = dependencies->GetChild(i)->FindChild("srcSubpass");
        SDObject *dst = dependencies->GetChild(i)->FindChild("dstSubpass");
        if((src && src->AsUInt32() == VK_SUBPASS_EXTERNAL) ||
           (dst && dst->AsUInt32() == VK_SUBPASS_EXTERNAL))
          viewOffsets->GetChild(i)->Int64() = 0;
      }
    }
    SDObject *multiviewDependencyCount = multiview->FindChild("dependencyCount");
    if(multiviewDependencyCount)
      multiviewDependencyCount->UInt64() = viewOffsets ? viewOffsets->NumChildren() : 0;

    MaskCorrelatedViewMasks(multiview->FindChild("correlationMaskCount"),
                            multiview->FindChild("pCorrelationMasks"), selectedViewMask);
  }

  // VkRenderPassCreateInfo2 stores multiview directly in the selected subpass and correlated view
  // masks in the top-level structure.
  if(!multiview)
  {
    for(size_t i = 0; i < subpasses->NumChildren(); ++i)
    {
      SDObject *viewMask = subpasses->GetChild(i)->FindChild("viewMask");
      if(viewMask)
        selectedViewMask |= viewMask->AsUInt32();
    }
  }
  MaskCorrelatedViewMasks(createInfo->FindChild("correlatedViewMaskCount"),
                          createInfo->FindChild("pCorrelatedViewMasks"), selectedViewMask);

  SDObject *inputAspects =
      FindStructuredType(createInfo, "VkRenderPassInputAttachmentAspectCreateInfo"_lit);
  if(inputAspects)
  {
    SDObject *references = inputAspects->FindChild("pAspectReferences");
    if(references)
    {
      StructuredObjectList originalReferences;
      references->TakeAllChildren(originalReferences);
      for(SDObject *reference : originalReferences)
      {
        SDObject *subpass = reference->FindChild("subpass");
        if(subpass && subpass->AsUInt32() >= firstSubpass &&
           subpass->AsUInt32() <= lastSubpass)
        {
          subpass->UInt64() = subpass->AsUInt32() - firstSubpass;
          references->AddAndOwnChild(reference);
        }
        else
        {
          delete reference;
        }
      }
      originalReferences.clear();

      SDObject *aspectReferenceCount = inputAspects->FindChild("aspectReferenceCount");
      if(aspectReferenceCount)
        aspectReferenceCount->UInt64() = references->NumChildren();
    }
  }

  return true;
}

void PatchAttachmentLoadOps(SDObject *object, bool patchInitialLayouts)
{
  if((object->name == "loadOp" || object->name == "stencilLoadOp") && object->IsEnum())
    object->UInt64() = (uint64_t)VK_ATTACHMENT_LOAD_OP_LOAD;

  if(patchInitialLayouts &&
     (object->name == "initialLayout" || object->name == "stencilInitialLayout") &&
     object->IsEnum() && object->AsUInt64() == (uint64_t)VK_IMAGE_LAYOUT_UNDEFINED)
    object->UInt64() = (uint64_t)VK_IMAGE_LAYOUT_GENERAL;

  for(size_t i = 0; i < object->NumChildren(); ++i)
    PatchAttachmentLoadOps(object->GetChild(i), patchInitialLayouts);
}

void SetSnapshotImageLayout(ImageState &state, ImageSubresourceRange range, VkImageLayout layout)
{
  if(layout == VK_IMAGE_LAYOUT_UNDEFINED)
    layout = VK_IMAGE_LAYOUT_GENERAL;

  range.Sanitise(state.GetImageInfo());
  state.subresourceStates.Split(range);

  for(auto it = state.subresourceStates.RangeBegin(range); it != state.subresourceStates.end(); ++it)
  {
    ImageSubresourceState sub = it->state();
    sub.oldLayout = sub.newLayout = layout;
    it->SetState(sub);
  }
}

bool DiscardPreActionSynchronisationChunk(uint32_t chunkID)
{
  switch((VulkanChunk)chunkID)
  {
    case VulkanChunk::vkCmdPipelineBarrier:
    case VulkanChunk::vkCmdPipelineBarrier2:
    case VulkanChunk::vkCmdSetEvent:
    case VulkanChunk::vkCmdResetEvent:
    case VulkanChunk::vkCmdWaitEvents:
    case VulkanChunk::vkCmdSetEvent2:
    case VulkanChunk::vkCmdResetEvent2:
    case VulkanChunk::vkCmdWaitEvents2:
    case VulkanChunk::CoherentMapWrite: return true;
    default: break;
  }

  return false;
}

bool IsCommandBufferBoundaryChunk(uint32_t chunkID)
{
  return chunkID == (uint32_t)VulkanChunk::vkBeginCommandBuffer ||
         chunkID == (uint32_t)VulkanChunk::vkEndCommandBuffer;
}
}    // namespace

VulkanReplay::VulkanReplay(WrappedVulkan *d)
{
  RenderDoc::Inst().RegisterMemoryRegion(this, sizeof(VulkanReplay));

  m_pDriver = d;
  m_Proxy = false;

  m_HighlightCache.driver = this;

  m_OutputWinID = 1;
  m_ActiveWinID = 0;
  m_BindDepth = false;

  m_DebugWidth = m_DebugHeight = 1;

  RDCEraseEl(m_DriverInfo);
}

VulkanDebugManager *VulkanReplay::GetDebugManager()
{
  return m_pDriver->GetDebugManager();
}

VulkanResourceManager *VulkanReplay::GetResourceManager()
{
  return m_pDriver->GetResourceManager();
}

void VulkanReplay::Shutdown()
{
  SAFE_DELETE(m_RGP);

  m_pDriver->Shutdown();
  delete m_pDriver;
}

RDResult VulkanReplay::FatalErrorCheck()
{
  return m_pDriver->FatalErrorCheck();
}

IReplayDriver *VulkanReplay::MakeDummyDriver()
{
  // gather up the shaders we've allocated to pass to the dummy driver
  rdcarray<const ShaderReflection *> shaders;
  for(auto it = m_pDriver->m_CreationInfo.m_ShaderModule.begin();
      it != m_pDriver->m_CreationInfo.m_ShaderModule.end(); it++)
  {
    for(auto reflit = it->second.m_Reflections.begin(); reflit != it->second.m_Reflections.end();
        ++reflit)
    {
      shaders.push_back(reflit->second.refl);
      reflit->second.refl = NULL;
    }
  }

  IReplayDriver *dummy = new DummyDriver(this, shaders, m_pDriver->DetachStructuredFile());

  return dummy;
}

rdcarray<GPUDevice> VulkanReplay::GetAvailableGPUs()
{
  rdcarray<GPUDevice> ret;

  // do a manual enumerate to avoid any possible remapping
  VkInstance instance = m_pDriver->GetInstance();

  uint32_t count = 0;
  VkResult vkr = ObjDisp(instance)->EnumeratePhysicalDevices(Unwrap(instance), &count, NULL);

  if(vkr != VK_SUCCESS)
    return ret;

  VkPhysicalDevice *devices = new VkPhysicalDevice[count];

  vkr = ObjDisp(instance)->EnumeratePhysicalDevices(Unwrap(instance), &count, devices);
  CHECK_VKR(m_pDriver, vkr);

  for(uint32_t p = 0; p < count; p++)
  {
    VkPhysicalDeviceProperties props = {};
    ObjDisp(instance)->GetPhysicalDeviceProperties(devices[p], &props);

    VkPhysicalDeviceDriverProperties driverProps = {};
    GetPhysicalDeviceDriverProperties(ObjDisp(instance), devices[p], driverProps);

    VkDriverInfo driverInfo(props, driverProps);
    GPUDevice dev;
    dev.vendor = driverInfo.Vendor();
    dev.deviceID = props.deviceID;
    dev.name = props.deviceName;
    dev.apis = {GraphicsAPI::Vulkan};

    // only set the driver name when it's useful to disambiguate
    dev.driver = HumanDriverName(driverProps.driverID);

    // don't add duplicate devices even if they get enumerated.
    if(ret.indexOf(dev) == -1)
      ret.push_back(dev);
  }

  // loop over devices and remove the driver string unless it's needed to disambiguate from another
  // identical device.
  for(size_t i = 0; i < ret.size(); i++)
  {
    bool needDriver = false;

    for(size_t j = 0; j < ret.size(); j++)
    {
      if(i == j)
        continue;

      if(ret[i].vendor == ret[j].vendor && ret[i].deviceID == ret[j].deviceID)
      {
        RDCASSERT(ret[i].driver != ret[j].driver);
        needDriver = true;
        break;
      }
    }

    if(!needDriver)
      ret[i].driver = rdcstr();
  }

  SAFE_DELETE_ARRAY(devices);

  return ret;
}

APIProperties VulkanReplay::GetAPIProperties()
{
  APIProperties ret = m_pDriver->APIProps;

  ret.pipelineType = GraphicsAPI::Vulkan;
  ret.localRenderer = GraphicsAPI::Vulkan;
  ret.degraded = false;
  ret.rgpCapture =
      (m_DriverInfo.vendor == GPUVendor::AMD || m_DriverInfo.vendor == GPUVendor::Samsung) &&
      m_RGP != NULL && m_RGP->DriverSupportsInterop();
  ret.shaderDebugging = true;
  ret.pixelHistory = true;

  return ret;
}

RDResult VulkanReplay::ReadLogInitialisation(RDCFile *rdc, bool storeStructuredBuffers)
{
  return m_pDriver->ReadLogInitialisation(rdc, storeStructuredBuffers);
}

void VulkanReplay::ReplayLog(uint32_t endEventID, ReplayLogType replayType)
{
  if(replayType == eReplay_OnlyDraw)
  {
    bool replayed = FetchShaderFeedback(endEventID);
    if(replayed)
      return;
  }
  m_pDriver->ReplayLog(0, endEventID, replayType);
}

SDFile *VulkanReplay::GetStructuredFile()
{
  return m_pDriver->GetStructuredFile();
}

RDResult VulkanReplay::CreateSingleActionCapture(uint32_t eventId, const rdcstr &path)
{
  if(path.empty())
    return RDResult(ResultCode::InvalidParameter, "The output path must not be empty");

  const ActionDescription *action = m_pDriver->GetAction(eventId);
  const ActionFlags firstWriterActions = ActionFlags::Drawcall | ActionFlags::MeshDispatch |
                                         ActionFlags::Dispatch | ActionFlags::Copy |
                                         ActionFlags::Resolve | ActionFlags::Clear;
  if(action == NULL || !(action->flags & firstWriterActions) ||
     action->flags & (ActionFlags::MultiAction | ActionFlags::Indirect))
  {
    return RDResult(ResultCode::APIUnsupported,
                    "The physical writer supports direct Draw/MeshDispatch/Dispatch/Copy/Resolve/"
                    "Clear actions only");
  }

  SingleActionSnapshot snapshot;
  RDResult result = BuildSingleActionSnapshot(eventId, snapshot);
  if(result != ResultCode::Succeeded)
    return result;

  return WriteSingleActionCapture(snapshot, path);
}

RDResult VulkanReplay::CreateActionRangeCapture(uint32_t firstEventId, uint32_t lastEventId,
                                                const rdcstr &path)
{
  if(firstEventId == lastEventId)
    return CreateSingleActionCapture(firstEventId, path);
  if(path.empty())
    return RDResult(ResultCode::InvalidParameter, "The output path must not be empty");

  SingleActionSnapshot snapshot;
  RDResult result = BuildExecutionRangeSnapshot(firstEventId, lastEventId, snapshot);
  if(result != ResultCode::Succeeded)
    return result;

  return WriteSingleActionCapture(snapshot, path);
}

RDResult VulkanReplay::CreateCommandBufferCapture(uint32_t eventId, const rdcstr &path)
{
  if(path.empty())
    return RDResult(ResultCode::InvalidParameter, "The output path must not be empty");
  SingleActionSnapshot snapshot;
  RDResult result = BuildCommandRangeSnapshot(eventId, eventId, true, snapshot);
  if(result != ResultCode::Succeeded)
    return result;
  return WriteSingleActionCapture(snapshot, path);
}

RDResult VulkanReplay::BuildExecutionRangeSnapshot(uint32_t firstEventId, uint32_t lastEventId,
                                                  SingleActionSnapshot &snapshot)
{
  SDFile *source = m_pDriver->GetStructuredFile();
  if(!source || firstEventId > lastEventId)
    return RDResult(ResultCode::InvalidParameter, "The structured event range is unavailable");

  const ActionFlags executable = ActionFlags::Drawcall | ActionFlags::MeshDispatch |
                                  ActionFlags::Dispatch | ActionFlags::Copy |
                                  ActionFlags::Resolve | ActionFlags::Clear;
  std::map<uint32_t, uint32_t> actionChunks;
  std::map<uint32_t, uint32_t> commandBufferBegins;
  std::function<void(const rdcarray<ActionDescription> &)> gather =
      [&](const rdcarray<ActionDescription> &actions) {
    for(const ActionDescription &action : actions)
    {
      if(action.flags & ActionFlags::CommandBufferBoundary && action.flags & ActionFlags::BeginPass)
        for(const APIEvent &event : action.events)
          if(event.eventId == action.eventId && event.chunkIndex != APIEvent::NoChunk &&
             event.chunkIndex < source->chunks.size() &&
             source->chunks[event.chunkIndex]->metadata.chunkID == (uint32_t)VulkanChunk::vkBeginCommandBuffer)
            commandBufferBegins[action.eventId] = event.chunkIndex;
      if(action.eventId >= firstEventId && action.eventId <= lastEventId &&
         action.flags & executable && !(action.flags & ActionFlags::MultiAction))
        for(const APIEvent &event : action.events)
          if(event.eventId == action.eventId && event.chunkIndex != APIEvent::NoChunk &&
             event.chunkIndex < source->chunks.size())
            actionChunks[action.eventId] = event.chunkIndex;
      gather(action.children);
    }
  };
  gather(m_FrameRecord.actionList);
  if(actionChunks.empty() || actionChunks.begin()->first != firstEventId ||
     actionChunks.rbegin()->first != lastEventId)
    return RDResult(ResultCode::InvalidParameter, "Select executable action endpoints");

  struct RecordingRange
  {
    uint32_t first, last, begin, end;
    ResourceId original, baked;
    bool stateOnly = false;
  };
  rdcarray<RecordingRange> ranges;
  uint32_t previousChunk = 0;
  for(const auto &action : actionChunks)
  {
    const SDObject *cmd = source->chunks[action.second]->FindChild("commandBuffer");
    if(!cmd || cmd->AsResourceId() == ResourceId())
      return RDResult(ResultCode::DataNotAvailable, "An action has no command-buffer recording");
    if(!ranges.empty() && ranges.back().original == cmd->AsResourceId() &&
       action.second > ranges.back().begin && action.second < ranges.back().end &&
       action.second > previousChunk)
    {
      ranges.back().last = action.first;
    }
    else
    {
      std::set<uint32_t> boundaries;
      RecordingRange range = {};
      range.first = range.last = action.first;
      if(!GatherRequiredCommandBufferChunks(*source, {action.second}, boundaries,
                                            range.original, range.baked) || boundaries.size() != 2)
        return RDResult(ResultCode::DataNotAvailable,
                        "Could not identify a selected command-buffer recording");
      range.begin = *boundaries.begin();
      range.end = *boundaries.rbegin();
      for(const RecordingRange &previous : ranges)
        if(previous.baked == range.baked)
          return RDResult(ResultCode::APIUnsupported,
                          "Repeated execution of a shared command-buffer recording is unsupported");
      ranges.push_back(range);
    }
    previousChunk = action.second;
  }

  // A primary containing only barriers or load/clear pass boundaries has no executable leaf.
  // Keep such recordings in the interior too, especially queue-family release/acquire halves.
  for(const auto &begin : commandBufferBegins)
  {
    if(begin.first <= firstEventId || begin.first >= lastEventId)
      continue;
    const SDChunk *chunk = source->chunks[begin.second];
    const SDObject *original = chunk->FindChild("CommandBuffer");
    const SDObject *baked = chunk->FindChild("BakedCommandBuffer");
    if(!original || !baked)
      return RDResult(ResultCode::APIDataCorrupted, "Incomplete command-buffer boundary");
    bool alreadyPlanned = false;
    for(const RecordingRange &range : ranges)
      alreadyPlanned |= range.baked == baked->AsResourceId();
    if(alreadyPlanned)
      continue;
    uint32_t executions = 0;
    for(const auto &other : commandBufferBegins)
    {
      const SDObject *otherBaked = source->chunks[other.second]->FindChild("BakedCommandBuffer");
      if(otherBaked && otherBaked->AsResourceId() == baked->AsResourceId())
        executions++;
    }
    if(executions != 1)
      return RDResult(ResultCode::APIUnsupported, "A synchronization-only recording is executed repeatedly");
    RecordingRange range = {};
    range.first = range.last = begin.first;
    range.begin = begin.second;
    range.original = original->AsResourceId();
    range.baked = baked->AsResourceId();
    range.stateOnly = true;
    std::set<uint32_t> boundaries;
    ResourceId recordedBaked;
    if(!GatherCommandBufferRecording(*source, range.original, begin.second + 1, boundaries,
                                     recordedBaked) || recordedBaked != range.baked || boundaries.size() != 2)
      return RDResult(ResultCode::DataNotAvailable, "A synchronization-only recording has no end");
    range.end = *boundaries.rbegin();
    ranges.push_back(range);
  }
  std::sort(ranges.begin(), ranges.end(), [](const RecordingRange &a, const RecordingRange &b) {
    return a.first < b.first;
  });
  if(ranges.size() == 1)
    return BuildCommandRangeSnapshot(firstEventId, lastEventId, false, snapshot);

  ResourceId lastGeneratedId = LastCaptureResourceId(*source);
  std::set<ResourceId> resources, descriptorSets;
  std::map<uint32_t, std::set<ResourceId>> submissionBuffers;
  snapshot.commandRange = true;
  snapshot.eventId = firstEventId;
  snapshot.lastEventId = lastEventId;
  for(size_t r = 0; r < ranges.size(); ++r)
  {
    const RecordingRange &range = ranges[r];
    SingleActionSnapshot part;
    // Plan each recording without taking a per-recording content snapshot. All resource bytes
    // are read once, below, at the global incoming point of the entire execution range.
    if(range.stateOnly)
    {
      part.retainedChunks.insert(range.begin);
      part.retainedChunks.insert(range.end);
      for(uint32_t i = range.begin + 1; i < range.end; ++i)
      {
        const SDObject *cmd = source->chunks[i]->FindChild("commandBuffer");
        if(cmd && cmd->AsResourceId() == range.original)
        {
          const rdcstr name = ToStr((VulkanChunk)source->chunks[i]->metadata.chunkID);
          if(name.contains("Query") || name.contains("Timestamp") || name.contains("WaitEvents") ||
             name.contains("ConditionalRendering") || name.contains("TransformFeedback") ||
             name == "vkCmdExecuteCommands")
            return RDResult(ResultCode::APIUnsupported,
                            "A synchronization-only recording needs unsupported external execution state");
          part.retainedChunks.insert(i);
        }
      }
    }
    else
    {
      RDResult result = BuildCommandRangeSnapshot(range.first, range.last, false, part, false,
                                                 &lastGeneratedId);
      if(result != ResultCode::Succeeded)
        return result;
    }
    if(r == 0)
    {
      snapshot.snapshotEventId = part.snapshotEventId;
      snapshot.initialImageLayouts = part.initialImageLayouts;
    }
    snapshot.retainedChunks.insert(part.retainedChunks.begin(), part.retainedChunks.end());
    snapshot.selectedEventIds.append(part.selectedEventIds);
    snapshot.actionEvents.append(part.actionEvents);
    for(const ActionSnapshotResource &resource : part.resources)
      resources.insert(resource.id);
    for(const ActionSnapshotDescriptors &descriptors : part.descriptorSets)
      descriptorSets.insert(descriptors.id);

    // The patch file owns its chunks. Transfer ownership, rebasing every index into the combined
    // plan; generated IDs were allocated from a shared capture-ID cursor above.
    uint32_t patchBase = (uint32_t)snapshot.rangePatches.chunks.size();
    for(SDChunk *chunk : part.rangePatches.chunks)
      snapshot.rangePatches.chunks.push_back(chunk);
    part.rangePatches.chunks.clear();
    for(const auto &patch : part.replacementChunks)
      snapshot.replacementChunks[patch.first] = patchBase + patch.second;
    for(const auto &extra : part.extraInitialisation)
      for(uint32_t patch : extra.second)
        snapshot.extraInitialisation[extra.first].push_back(patchBase + patch);
    for(const auto &dependency : part.initialisationDependencies)
      snapshot.initialisationDependencies[patchBase + dependency.first] = patchBase + dependency.second;

    uint32_t submission = ~0U;
    ResourceId reference = range.baked;
    for(uint32_t i = 0; i < source->chunks.size(); ++i)
      if(IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID) &&
         StructuredObjectReferencesResource(source->chunks[i], range.baked))
      {
        if(submission != ~0U)
          return RDResult(ResultCode::APIUnsupported,
                          "A selected recording is referenced by multiple queue submissions");
        submission = i;
      }
    if(submission == ~0U)
    {
      reference = range.original;
      for(uint32_t i = 0; i < source->chunks.size(); ++i)
        if(IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID) &&
           StructuredObjectReferencesResource(source->chunks[i], range.original) && i > range.end)
        {
          submission = i;
          break;
        }
    }
    if(submission == ~0U)
      return RDResult(ResultCode::DataNotAvailable,
                      "Could not trace a selected recording to its queue submission");
    submissionBuffers[submission].insert(reference);
  }

  // Keep every selected queue and submit entry in source execution order. Semaphore/timeline
  // arrays and their pNext counts remain intact; only command-buffer arrays (and device masks)
  // are filtered. Include synchronization-only submits between the selected submissions too.
  const uint32_t firstSubmit = submissionBuffers.begin()->first;
  const uint32_t lastSubmit = submissionBuffers.rbegin()->first;
  for(uint32_t i = firstSubmit; i <= lastSubmit; ++i)
  {
    if(!IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID))
    {
      const VulkanChunk chunkID = (VulkanChunk)source->chunks[i]->metadata.chunkID;
      const rdcstr name = ToStr(chunkID);
      // Internal chunks have descriptive display names, not their enum identifiers.
      // In-range coherent writes must execute after the incoming resource snapshot.
      if(chunkID == VulkanChunk::CoherentMapWrite || name == "vkFlushMappedMemoryRanges" ||
         name == "vkUnmapMemory" || name.beginsWith("vkUpdateDescriptorSet") ||
         name == "vkTransitionImageLayout" || name == "vkQueueWaitIdle" || name == "vkDeviceWaitIdle")
        snapshot.retainedChunks.insert(i);
      continue;
    }
    auto selected = submissionBuffers.find(i);
    const std::set<ResourceId> empty;
    SDChunk *submit = source->chunks[i]->Duplicate();
    if(!PatchQueueSubmitForCommandBuffers(submit,
          selected == submissionBuffers.end() ? empty : selected->second, true))
    {
      delete submit;
      if(selected != submissionBuffers.end())
        return RDResult(ResultCode::APIDataCorrupted, "Could not filter a selected queue submission");
      continue;
    }
    uint32_t patch = (uint32_t)snapshot.rangePatches.chunks.size();
    snapshot.rangePatches.chunks.push_back(submit);
    snapshot.replacementChunks[i] = patch;
    snapshot.retainedChunks.insert(i);
    snapshot.queueSubmitChunks.insert(i);
  }

  m_pDriver->ReplayLog(0, snapshot.snapshotEventId, eReplay_WithoutDraw);
  snapshot.renderState = m_pDriver->m_RenderState;
  for(uint32_t index : snapshot.retainedChunks)
    GatherStructuredResourceIds(source->chunks[index], resources);
  resources.insert(descriptorSets.begin(), descriptorSets.end());
  rdcarray<ResourceId> pending;
  for(ResourceId id : resources)
    pending.push_back(id);
  for(size_t i = 0; i < pending.size(); ++i)
  {
    ResourceId id = pending[i];
    auto add = [&](ResourceId resource) {
      if(resource != ResourceId() && resources.insert(resource).second)
        pending.push_back(resource);
    };
    auto view = m_pDriver->m_CreationInfo.m_ImageView.find(id);
    if(view != m_pDriver->m_CreationInfo.m_ImageView.end())
      add(view->second.image);
    auto bufferView = m_pDriver->m_CreationInfo.m_BufferView.find(id);
    if(bufferView != m_pDriver->m_CreationInfo.m_BufferView.end())
      add(bufferView->second.buffer);
    auto framebuffer = m_pDriver->m_CreationInfo.m_Framebuffer.find(id);
    if(framebuffer != m_pDriver->m_CreationInfo.m_Framebuffer.end())
      for(const auto &attachment : framebuffer->second.attachments)
        add(attachment.createdView);
    auto state = m_pDriver->m_DescriptorSetState.find(id);
    if(state == m_pDriver->m_DescriptorSetState.end())
    {
      if(descriptorSets.find(id) != descriptorSets.end())
        return RDResult(ResultCode::DataNotAvailable, "A descriptor set has no incoming state");
      continue;
    }
    ActionSnapshotDescriptors copy;
    copy.id = id;
    DescriptorSetSlot *slots = NULL;
    uint32_t count = 0;
    byte *inlineData = NULL;
    size_t inlineSize = 0;
    state->second.data.copy(slots, count, inlineData, inlineSize);
    copy.slots.assign(slots, count);
    copy.inlineData.assign(inlineData, inlineSize);
    delete[] slots;
    FreeAlignedBuffer(inlineData);
    for(const DescriptorSetSlot &slot : copy.slots)
    {
      add(slot.resource);
      add(slot.sampler);
    }
    snapshot.descriptorSets.push_back(std::move(copy));
  }
  for(ResourceId id : resources)
  {
    RDResult result = AddActionSnapshotResource(snapshot.snapshotEventId, id, snapshot);
    if(result != ResultCode::Succeeded)
      return result;
  }
  RDResult result = CaptureActionSnapshotResources(snapshot.snapshotEventId, snapshot);
  if(result != ResultCode::Succeeded)
    return result;
  for(const SingleActionSnapshot::ImageLayoutOverride &layout : snapshot.initialImageLayouts)
    for(ActionSnapshotResource &resource : snapshot.resources)
      if(resource.id == layout.image)
        SetSnapshotImageLayout(resource.imageState, layout.range, layout.layout);

  RDCLOG("Capture export mode: ExecutionRange, events %u-%u, %zu recordings, %zu submissions",
         firstEventId, lastEventId, ranges.size(), snapshot.queueSubmitChunks.size());
  return ResultCode::Succeeded;
}

RDResult VulkanReplay::BuildCommandRangeSnapshot(uint32_t firstEventId, uint32_t lastEventId,
                                                bool wholeCommandBuffer,
                                                SingleActionSnapshot &snapshot,
                                                bool captureContents, ResourceId *lastGeneratedId)
{
  SDFile *source = m_pDriver->GetStructuredFile();
  if(source == NULL || firstEventId > lastEventId)
    return RDResult(ResultCode::InvalidParameter, "The structured action range is unavailable");

  const ActionFlags executable = ActionFlags::Drawcall | ActionFlags::MeshDispatch |
                                  ActionFlags::Dispatch | ActionFlags::Copy |
                                  ActionFlags::Resolve | ActionFlags::Clear;
  std::map<uint32_t, const ActionDescription *> actions;
  std::map<uint32_t, uint32_t> eventChunks;
  std::function<void(const rdcarray<ActionDescription> &)> gather =
      [&](const rdcarray<ActionDescription> &list) {
    for(const ActionDescription &action : list)
    {
      for(const APIEvent &event : action.events)
      {
        if(event.chunkIndex == APIEvent::NoChunk || event.chunkIndex >= source->chunks.size())
          continue;
        eventChunks[event.eventId] = event.chunkIndex;
        if(event.eventId == action.eventId && action.flags & executable &&
           !(action.flags & ActionFlags::MultiAction))
          actions[action.eventId] = &action;
      }
      gather(action.children);
    }
  };
  gather(m_FrameRecord.actionList);
  if(actions.find(firstEventId) == actions.end() || actions.find(lastEventId) == actions.end())
    return RDResult(ResultCode::InvalidParameter, "Select executable action endpoints");

  std::set<uint32_t> endpoints = {eventChunks[firstEventId], eventChunks[lastEventId]};
  std::set<uint32_t> recording;
  ResourceId commandBuffer, baked;
  if(!GatherRequiredCommandBufferChunks(*source, endpoints, recording, commandBuffer, baked) ||
     recording.size() != 2)
    return RDResult(ResultCode::APIUnsupported,
                    "The selection must belong to one command-buffer recording");
  const uint32_t recordingBegin = *recording.begin(), recordingEnd = *recording.rbegin();
  for(uint32_t endpoint : endpoints)
    if(endpoint <= recordingBegin || endpoint >= recordingEnd)
      return RDResult(ResultCode::APIUnsupported, "The selection spans command-buffer recordings");

  bool submitted = false;
  for(const SDChunk *chunk : source->chunks)
    if(IsQueueSubmitChunk(chunk->metadata.chunkID) &&
       (StructuredObjectReferencesResource(chunk, baked) ||
        StructuredObjectReferencesResource(chunk, commandBuffer)))
      submitted = true;
  if(!submitted)
    return RDResult(ResultCode::APIUnsupported,
                    "General range export currently requires a directly submitted primary command buffer");

  auto inRecording = [&](uint32_t index) {
    const SDObject *cmd = source->chunks[index]->FindChild("commandBuffer");
    return index > recordingBegin && index < recordingEnd && cmd &&
           cmd->AsResourceId() == commandBuffer;
  };

  // Action IDs identify execution instances, whereas chunk indices identify recorded commands.
  // Never infer an execution instance just from the original VkCommandBuffer handle.
  uint32_t instanceFirst = firstEventId, instanceLast = firstEventId;
  auto anchor = actions.find(firstEventId);
  for(auto it = anchor; it != actions.begin();)
  {
    --it;
    if(!inRecording(eventChunks[it->first]) || eventChunks[it->first] >= eventChunks[instanceFirst])
      break;
    instanceFirst = it->first;
  }
  for(auto it = std::next(anchor); it != actions.end(); ++it)
  {
    if(!inRecording(eventChunks[it->first]) || eventChunks[it->first] <= eventChunks[instanceLast])
      break;
    instanceLast = it->first;
  }
  if(lastEventId > instanceLast)
    return RDResult(ResultCode::APIUnsupported,
                    "The selection spans command-buffer execution instances");

  wholeCommandBuffer |= firstEventId == instanceFirst && lastEventId == instanceLast;
  if(wholeCommandBuffer)
  {
    firstEventId = instanceFirst;
    lastEventId = instanceLast;
  }
  const bool includeRecordingStart = firstEventId == instanceFirst;
  const bool includeRecordingEnd = lastEventId == instanceLast;
  snapshot.retainedChunks.insert(recordingBegin);
  snapshot.retainedChunks.insert(recordingEnd);

  std::set<uint32_t> selectedEvents, selectedChunks;
  for(auto it = actions.lower_bound(firstEventId); it != actions.end() && it->first <= lastEventId; ++it)
  {
    if(!inRecording(eventChunks[it->first]))
      return RDResult(ResultCode::APIUnsupported,
                      "The selection includes a different or secondary command buffer");
    if(it->second->flags & ActionFlags::Indirect)
      return RDResult(ResultCode::APIUnsupported, "Indirect action export is not supported yet");
    selectedEvents.insert(it->first);
    selectedChunks.insert(eventChunks[it->first]);
    snapshot.actionEvents.append(it->second->events);
    snapshot.selectedEventIds.push_back(it->first);
  }
  if(HasSharedActionChunk(m_FrameRecord.actionList, selectedEvents, selectedChunks))
    return RDResult(ResultCode::APIUnsupported,
                    "The command buffer is executed repeatedly; exporting shared action chunks is unsupported");

  const uint32_t firstChunk = eventChunks[firstEventId], lastChunk = eventChunks[lastEventId];
  if(firstChunk > lastChunk)
    return RDResult(ResultCode::APIUnsupported, "The selected commands are not in recording order");

  struct Pass
  {
    uint32_t begin = 0, end = 0;
    rdcarray<uint32_t> transitions;
    bool dynamic = false;
  };
  rdcarray<Pass> passes;
  Pass current;
  bool active = false;
  for(uint32_t i = recordingBegin + 1; i < recordingEnd; ++i)
  {
    if(!inRecording(i))
      continue;
    const uint32_t id = source->chunks[i]->metadata.chunkID;
    if(IsRenderPassBeginChunk(id))
    {
      if(active)
        return RDResult(ResultCode::APIDataCorrupted, "Nested render-pass boundaries");
      current = Pass();
      current.begin = i;
      current.dynamic = id == (uint32_t)VulkanChunk::vkCmdBeginRendering;
      if(current.dynamic)
      {
        const SDObject *info = source->chunks[i]->FindChild("pRenderingInfo");
        const SDObject *flags = info ? info->FindChild("flags") : NULL;
        if(!flags || (flags->AsUInt64() & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
          return RDResult(ResultCode::APIUnsupported,
                          "Suspended/resumed dynamic rendering cannot be range-exported");
      }
      active = true;
    }
    else if(IsRenderPassEndChunk(id))
    {
      if(!active)
        return RDResult(ResultCode::APIUnsupported, "Inherited render-pass range export is unsupported");
      current.end = i;
      passes.push_back(current);
      active = false;
    }
    else if(id == (uint32_t)VulkanChunk::vkCmdNextSubpass ||
            id == (uint32_t)VulkanChunk::vkCmdNextSubpass2)
    {
      current.transitions.push_back(i);
    }
  }
  if(active)
    return RDResult(ResultCode::APIDataCorrupted, "Unclosed render pass in command-buffer recording");

  snapshot.commandRange = true;
  snapshot.wholeCommandBuffer = wholeCommandBuffer;
  snapshot.eventId = firstEventId;
  snapshot.lastEventId = lastEventId;

  std::set<uint32_t> physicalChunks;
  // All physical actions, including pass boundaries, must be excluded from incoming state.
  std::set<uint32_t> none;
  GatherDiscardedActionChunks(m_FrameRecord.actionList, none, physicalChunks);
  uint32_t activeExternalScopes = 0;
  for(uint32_t i = recordingBegin + 1; i < recordingEnd; ++i)
  {
    if(!inRecording(i))
      continue;
    const SDChunk *chunk = source->chunks[i];
    const uint32_t id = chunk->metadata.chunkID;
    const rdcstr commandName = ToStr((VulkanChunk)id);
    if(commandName.contains("BeginQuery") || commandName.contains("BeginConditionalRendering") ||
       commandName.contains("BeginTransformFeedback"))
      activeExternalScopes++;
    if(i == firstChunk && activeExternalScopes)
      return RDResult(ResultCode::APIUnsupported,
                      "The range starts inside a query, conditional rendering or transform feedback scope");
    if((commandName.contains("EndQuery") || commandName.contains("EndConditionalRendering") ||
        commandName.contains("EndTransformFeedback")) && activeExternalScopes)
      activeExternalScopes--;
    bool retain = wholeCommandBuffer || (i >= firstChunk && i <= lastChunk) ||
                  (includeRecordingStart && i < firstChunk) ||
                  (includeRecordingEnd && i > lastChunk);
    if(!retain && i < firstChunk && physicalChunks.find(i) == physicalChunks.end())
    {
      // Only state setters are replayed before the range. Earlier memory operations and
      // synchronisation have already been materialised in the incoming resource snapshot.
      const rdcstr name = ToStr((VulkanChunk)id);
      retain = !DiscardPreActionSynchronisationChunk(id) &&
               (name.beginsWith("vkCmdBind") || name.beginsWith("vkCmdSet") ||
                name.beginsWith("vkCmdPush"));
    }
    if(retain)
    {
      if(id == (uint32_t)VulkanChunk::vkCmdExecuteCommands)
        return RDResult(ResultCode::APIUnsupported,
                        "General range export does not yet support nested secondary command buffers");
      const rdcstr name = ToStr((VulkanChunk)id);
      if(name.contains("Query") || name.contains("Timestamp") || name.contains("ConditionalRendering") ||
         name.contains("TransformFeedback") || name.contains("WaitEvents"))
        return RDResult(ResultCode::APIUnsupported,
                        "Query, conditional rendering, transform feedback and event waits need external state and cannot be range-exported yet");
      snapshot.retainedChunks.insert(i);
    }
  }

  auto addPatch = [&](SDChunk *chunk) {
    chunk->metadata.length = 0;
    uint32_t index = (uint32_t)snapshot.rangePatches.chunks.size();
    snapshot.rangePatches.chunks.push_back(chunk);
    return index;
  };
  ResourceId lastCaptureId = lastGeneratedId ? *lastGeneratedId : LastCaptureResourceId(*source);
  auto newCaptureId = [&]() {
    lastCaptureId = ResourceIDGen::GetNextCaptureID(lastCaptureId);
    if(lastGeneratedId)
      *lastGeneratedId = lastCaptureId;
    return lastCaptureId;
  };
  auto findCreation = [&](VulkanChunk id, const char *field, ResourceId resource) {
    for(uint32_t i = 0; i < source->chunks.size(); ++i)
      if(source->chunks[i]->metadata.chunkID == (uint32_t)id)
      {
        const SDObject *object = source->chunks[i]->FindChild(field);
        if(object && object->AsResourceId() == resource)
          return i;
      }
    return ~0U;
  };
  bool samePass = false;
  // A truncated leading pass loads the incoming snapshot. A truncated trailing pass retains only
  // the selected subpasses. Clone per pass instance so reusing an RP/pipeline later stays valid.
  for(const Pass &pass : passes)
  {
    if((!includeRecordingStart && pass.end < firstChunk) ||
       (!includeRecordingEnd && pass.begin > lastChunk))
      continue;
    const bool partialBegin = !includeRecordingStart && pass.begin < firstChunk && firstChunk < pass.end;
    const bool partialEnd = !includeRecordingEnd && pass.begin < lastChunk && lastChunk < pass.end;
    samePass |= partialBegin && partialEnd;
    snapshot.retainedChunks.insert(pass.begin);
    snapshot.retainedChunks.insert(pass.end);
    uint32_t firstSubpass = 0, lastSubpass = (uint32_t)pass.transitions.size();
    for(uint32_t transition : pass.transitions)
    {
      if(partialBegin && transition < firstChunk)
        firstSubpass++;
      if(partialEnd && transition > lastChunk)
        lastSubpass--;
      if((!partialBegin || transition > firstChunk) && (!partialEnd || transition < lastChunk))
        snapshot.retainedChunks.insert(transition);
    }
    if(!partialBegin && !partialEnd)
      continue;

    SDChunk *begin = source->chunks[pass.begin]->Duplicate();
    snapshot.replacementChunks[pass.begin] = addPatch(begin);
    if(pass.dynamic)
    {
      const SDObject *info = begin->FindChild("pRenderingInfo");
      const SDObject *flags = info ? info->FindChild("flags") : NULL;
      if(flags && (flags->AsUInt64() & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
        return RDResult(ResultCode::APIUnsupported, "Suspended/resumed dynamic rendering cannot be cropped");
      if(partialBegin)
        PatchAttachmentLoadOps(begin, false);
      continue;
    }

    SDObject *beginInfo = begin->FindChild("RenderPassBegin");
    if(beginInfo == NULL || !beginInfo->FindChild("renderPass") || !beginInfo->FindChild("framebuffer"))
      return RDResult(ResultCode::APIDataCorrupted, "Incomplete render-pass begin");
    const ResourceId rp = beginInfo->FindChild("renderPass")->AsResourceId();
    const ResourceId fb = beginInfo->FindChild("framebuffer")->AsResourceId();
    auto framebuffer = m_pDriver->m_CreationInfo.m_Framebuffer.find(fb);
    if(framebuffer == m_pDriver->m_CreationInfo.m_Framebuffer.end() || framebuffer->second.imageless)
      return RDResult(ResultCode::APIUnsupported, "Imageless framebuffer cropping is unsupported");
    uint32_t rpSource = findCreation(VulkanChunk::vkCreateRenderPass, "RenderPass", rp);
    if(rpSource == ~0U)
      rpSource = findCreation(VulkanChunk::vkCreateRenderPass2, "RenderPass", rp);
    uint32_t fbSource = findCreation(VulkanChunk::vkCreateFramebuffer, "Framebuffer", fb);
    if(rpSource == ~0U || fbSource == ~0U)
      return RDResult(ResultCode::DataNotAvailable, "Render-pass creation records are unavailable");
    ResourceId newRP = newCaptureId(), newFB = newCaptureId();
    SDChunk *rpChunk = source->chunks[rpSource]->Duplicate();
    const uint32_t rpPatch = addPatch(rpChunk);
    SetStructuredResourceId(rpChunk->FindChild("RenderPass"), newRP);
    if(!RetainRenderPassSubpassRange(rpChunk, firstSubpass, lastSubpass))
      return RDResult(ResultCode::APIUnsupported, "Cannot crop this render-pass subpass structure");
    if(partialBegin)
      PatchAttachmentLoadOps(rpChunk, true);
    snapshot.extraInitialisation[rpSource].push_back(rpPatch);
    SDChunk *fbChunk = source->chunks[fbSource]->Duplicate();
    const uint32_t fbPatch = addPatch(fbChunk);
    SetStructuredResourceId(fbChunk->FindChild("Framebuffer"), newFB);
    SetStructuredResourceId(fbChunk->FindChild("CreateInfo")->FindChild("renderPass"), newRP);
    snapshot.extraInitialisation[fbSource].push_back(fbPatch);
    snapshot.initialisationDependencies[fbPatch] = rpPatch;
    SetStructuredResourceId(beginInfo->FindChild("renderPass"), newRP);
    SetStructuredResourceId(beginInfo->FindChild("framebuffer"), newFB);

    std::map<ResourceId, ResourceId> pipelines;
    std::set<uint32_t> neededBinds;
    uint32_t boundPipelineChunk = ~0U;
    for(uint32_t i = recordingBegin + 1; i < pass.end; ++i)
    {
      if(!inRecording(i))
        continue;
      const SDChunk *chunk = source->chunks[i];
      if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindPipeline)
      {
        const SDObject *point = chunk->FindChild("pipelineBindPoint");
        if(point && point->AsUInt64() == VK_PIPELINE_BIND_POINT_GRAPHICS)
          boundPipelineChunk = i;
      }
      if(i > pass.begin && selectedChunks.find(i) != selectedChunks.end() &&
         boundPipelineChunk != ~0U)
      {
        // Bindings from an earlier pass may be overwritten before the first retained draw.
        // Cloning those against this pass can produce an incompatible, unused pipeline.
        for(auto selected : selectedEvents)
          if(eventChunks[selected] == i &&
             actions[selected]->flags & (ActionFlags::Drawcall | ActionFlags::MeshDispatch))
            neededBinds.insert(boundPipelineChunk);
      }
    }
    auto patchBind = [&](uint32_t index) -> RDResult {
      const SDChunk *chunk = source->chunks[index];
      if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkCmdBindPipeline)
        return ResultCode::Succeeded;
      const SDObject *point = chunk->FindChild("pipelineBindPoint");
      const SDObject *object = chunk->FindChild("pipeline");
      if(!point || !object || point->AsUInt64() != VK_PIPELINE_BIND_POINT_GRAPHICS)
        return ResultCode::Succeeded;
      ResourceId pipeline = object->AsResourceId();
      uint32_t creation = findCreation(VulkanChunk::vkCreateGraphicsPipelines, "Pipeline", pipeline);
      if(creation == ~0U)
        return RDResult(ResultCode::DataNotAvailable, "Graphics pipeline creation record is missing");
      const SDObject *sourceInfo = source->chunks[creation]->FindChild("CreateInfo");
      const SDObject *subpass = sourceInfo ? sourceInfo->FindChild("subpass") : NULL;
      if(!subpass || subpass->AsUInt32() < firstSubpass || subpass->AsUInt32() > lastSubpass)
        return ResultCode::Succeeded; // State for a discarded subpass; no retained draw uses it.
      if(pipelines.find(pipeline) == pipelines.end())
      {
        ResourceId newPipeline = newCaptureId();
        pipelines[pipeline] = newPipeline;
        SDChunk *clone = source->chunks[creation]->Duplicate();
        uint32_t patch = addPatch(clone);
        SetStructuredResourceId(clone->FindChild("Pipeline"), newPipeline);
        // Inline shader modules are created by this record, not merely referenced by it.
        // A cloned pipeline must not create them again under the original resource IDs.
        SDObject *inlineShaders = clone->FindChild("InlineShaderIDs");
        if(inlineShaders)
          for(size_t shader = 0; shader < inlineShaders->NumChildren(); ++shader)
            if(inlineShaders->GetChild(shader)->AsResourceId() != ResourceId())
              SetStructuredResourceId(inlineShaders->GetChild(shader), newCaptureId());
        SDObject *info = clone->FindChild("CreateInfo");
        SetStructuredResourceId(info->FindChild("renderPass"), newRP);
        info->FindChild("subpass")->UInt64() -= firstSubpass;
        snapshot.extraInitialisation[creation].push_back(patch);
        snapshot.initialisationDependencies[patch] = rpPatch;
      }
      SDChunk *bind = chunk->Duplicate();
      SetStructuredResourceId(bind->FindChild("pipeline"), pipelines[pipeline]);
      snapshot.replacementChunks[index] = addPatch(bind);
      return ResultCode::Succeeded;
    };
    // Include the last graphics bind before the pass as incoming state, plus every bind in it.
    uint32_t incomingBind = ~0U;
    for(uint32_t i : snapshot.retainedChunks)
    {
      if(i < pass.begin && neededBinds.find(i) != neededBinds.end())
      {
        const SDObject *point = source->chunks[i]->FindChild("pipelineBindPoint");
        if(point && point->AsUInt64() == VK_PIPELINE_BIND_POINT_GRAPHICS)
          incomingBind = i;
      }
      if(i > pass.begin && i < pass.end && neededBinds.find(i) != neededBinds.end())
      {
        RDResult result = patchBind(i);
        if(result != ResultCode::Succeeded)
          return result;
      }
    }
    if(incomingBind != ~0U)
    {
      // Rewriting an earlier bind could affect an intervening retained pass. Insert its patched
      // copy immediately after this pass's Begin instead.
      auto previousPatch = snapshot.replacementChunks.find(incomingBind);
      uint32_t previousIndex = previousPatch == snapshot.replacementChunks.end() ? ~0U : previousPatch->second;
      RDResult result = patchBind(incomingBind);
      if(result != ResultCode::Succeeded)
        return result;
      auto patched = snapshot.replacementChunks.find(incomingBind);
      if(patched != snapshot.replacementChunks.end())
      {
        snapshot.extraInitialisation[pass.begin].push_back(patched->second);
        if(previousIndex == ~0U)
          snapshot.replacementChunks.erase(patched);
        else
          patched->second = previousIndex;
      }
    }
  }

  // Capture resources at the first retained operation, before any of its writes. When retaining
  // the recording start, use its vkBeginCommandBuffer event so load/clear and pre-draw copies
  // have not executed yet. Recordings can be interleaved in chunk order, so a chunk-index range
  // can include events from another command buffer. Match the exact begin chunk and choose its
  // latest occurrence before this execution instance's first action instead.
  uint32_t snapshotEvent = firstEventId;
  if(includeRecordingStart)
  {
    bool foundRecordingBegin = false;
    for(auto it = eventChunks.upper_bound(instanceFirst); it != eventChunks.begin();)
    {
      --it;
      if(it->second == recordingBegin)
      {
        snapshotEvent = it->first;
        foundRecordingBegin = true;
        break;
      }
    }
    if(!foundRecordingBegin)
      return RDResult(ResultCode::DataNotAvailable,
                      "The command-buffer execution's begin event is unavailable");
  }
  snapshot.snapshotEventId = snapshotEvent;
  m_pDriver->ReplayLog(0, snapshotEvent, eReplay_WithoutDraw);
  snapshot.renderState = m_pDriver->m_RenderState;

  std::set<ResourceId> resources;
  for(uint32_t index : snapshot.retainedChunks)
    GatherStructuredResourceIds(source->chunks[index], resources);
  for(const auto &usage : m_pDriver->m_ResourceUses)
    for(const EventUsage &event : usage.second)
      if(event.eventId >= firstEventId && event.eventId <= lastEventId)
        resources.insert(usage.first);
  // Descriptors and views hide buffer/image handles from the command chunks. Follow their
  // dependencies conservatively; do not use graphics-only reflection to trim compute inputs.
  rdcarray<ResourceId> pending;
  for(ResourceId id : resources)
    pending.push_back(id);
  for(size_t i = 0; i < pending.size(); ++i)
  {
    ResourceId id = pending[i];
    auto add = [&](ResourceId resource) {
      if(resource != ResourceId() && resources.insert(resource).second)
        pending.push_back(resource);
    };
    auto view = m_pDriver->m_CreationInfo.m_ImageView.find(id);
    if(view != m_pDriver->m_CreationInfo.m_ImageView.end())
      add(view->second.image);
    auto bufferView = m_pDriver->m_CreationInfo.m_BufferView.find(id);
    if(bufferView != m_pDriver->m_CreationInfo.m_BufferView.end())
      add(bufferView->second.buffer);
    auto framebuffer = m_pDriver->m_CreationInfo.m_Framebuffer.find(id);
    if(framebuffer != m_pDriver->m_CreationInfo.m_Framebuffer.end())
      for(const auto &attachment : framebuffer->second.attachments)
        add(attachment.createdView);
    auto descriptor = m_pDriver->m_DescriptorSetState.find(id);
    if(descriptor != m_pDriver->m_DescriptorSetState.end())
    {
      ActionSnapshotDescriptors copy;
      copy.id = id;
      DescriptorSetSlot *slots = NULL;
      uint32_t count = 0;
      byte *inlineData = NULL;
      size_t inlineSize = 0;
      descriptor->second.data.copy(slots, count, inlineData, inlineSize);
      copy.slots.assign(slots, count);
      copy.inlineData.assign(inlineData, inlineSize);
      delete[] slots;
      FreeAlignedBuffer(inlineData);
      for(const DescriptorSetSlot &slot : copy.slots)
      {
        add(slot.resource);
        add(slot.sampler);
      }
      snapshot.descriptorSets.push_back(std::move(copy));
    }
    RDResult result = AddActionSnapshotResource(snapshotEvent, id, snapshot);
    if(result != ResultCode::Succeeded)
      return result;
  }
  if(captureContents)
  {
    RDResult result = CaptureActionSnapshotResources(snapshotEvent, snapshot);
    if(result != ResultCode::Succeeded)
      return result;
  }

  // A leading cropped classic pass starts with the snapshot rather than the original load.
  // Its cloned initialLayout must agree with CaptureBegin's image-state table.
  if(!includeRecordingStart)
    for(const Pass &pass : passes)
      if(!pass.dynamic && pass.begin < firstChunk && firstChunk < pass.end)
      {
        const SDObject *info = source->chunks[pass.begin]->FindChild("RenderPassBegin");
        ResourceId rp = info->FindChild("renderPass")->AsResourceId();
        ResourceId fb = info->FindChild("framebuffer")->AsResourceId();
        const auto &attachments = m_pDriver->m_CreationInfo.m_RenderPass[rp].attachments;
        const auto &views = m_pDriver->m_CreationInfo.m_Framebuffer[fb].attachments;
        if(attachments.size() != views.size())
          return RDResult(ResultCode::APIDataCorrupted, "Framebuffer attachment count mismatch");
        for(size_t a = 0; a < views.size(); ++a)
        {
          const auto &view = m_pDriver->m_CreationInfo.m_ImageView[views[a].createdView];
          for(ActionSnapshotResource &resource : snapshot.resources)
            if(resource.id == view.image)
            {
              ImageSubresourceRange range(view.range);
              if(range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT)
              {
                ImageSubresourceRange stencil = range;
                stencil.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
                SetSnapshotImageLayout(resource.imageState, stencil, attachments[a].stencilInitialLayout);
                snapshot.initialImageLayouts.push_back(
                    {resource.id, stencil, attachments[a].stencilInitialLayout});
              }
              range.aspectMask &= ~VK_IMAGE_ASPECT_STENCIL_BIT;
              if(range.aspectMask)
              {
                SetSnapshotImageLayout(resource.imageState, range, attachments[a].initialLayout);
                snapshot.initialImageLayouts.push_back(
                    {resource.id, range, attachments[a].initialLayout});
              }
            }
        }
      }
  if(captureContents)
  {
    // The single-recording entry point uses the same explicit submission plan as a multi-queue
    // range. Prefer the baked ID, which identifies the recording rather than a reused handle.
    uint32_t submitIndex = ~0U;
    ResourceId reference = baked;
    for(uint32_t i = 0; i < source->chunks.size(); ++i)
      if(IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID) &&
         StructuredObjectReferencesResource(source->chunks[i], baked))
      {
        submitIndex = i;
        break;
      }
    if(submitIndex == ~0U)
      for(uint32_t i = 0; i < source->chunks.size(); ++i)
        if(IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID) &&
           StructuredObjectReferencesResource(source->chunks[i], commandBuffer))
        {
          submitIndex = i;
          reference = commandBuffer;
          break;
        }
    if(submitIndex == ~0U)
      return RDResult(ResultCode::DataNotAvailable, "The command-buffer submission is unavailable");
    SDChunk *submit = source->chunks[submitIndex]->Duplicate();
    const uint32_t patch = addPatch(submit);
    if(!PatchQueueSubmitForCommandBuffers(submit, {reference}, false))
      return RDResult(ResultCode::APIDataCorrupted, "Could not filter the command-buffer submission");
    snapshot.replacementChunks[submitIndex] = patch;
    snapshot.retainedChunks.insert(submitIndex);
    snapshot.queueSubmitChunks.insert(submitIndex);
  }
  RDCLOG("Capture export mode: %s, events %u-%u", wholeCommandBuffer ? "CommandBuffer" :
             samePass ? "RenderPassRange" : "CommandBufferRange", firstEventId, lastEventId);
  return ResultCode::Succeeded;
}

RDResult VulkanReplay::BuildSingleActionSnapshot(uint32_t eventId, SingleActionSnapshot &snapshot,
                                                 bool captureContents, bool fetchFeedback)
{
  const ActionDescription *action = m_pDriver->GetAction(eventId);
  if(action == NULL)
    return RDResult(ResultCode::InvalidParameter,
                    StringFormat::Fmt("Event %u does not identify a Vulkan action", eventId));

  const ActionFlags exportable = ActionFlags::Drawcall | ActionFlags::Dispatch |
                                 ActionFlags::MeshDispatch | ActionFlags::Copy |
                                 ActionFlags::Resolve | ActionFlags::Clear;

  if(!(action->flags & exportable) || action->flags & ActionFlags::MultiAction)
  {
    return RDResult(ResultCode::InvalidParameter,
                    StringFormat::Fmt("Event %u is not a single exportable Vulkan action", eventId));
  }

  // Reconstruct the state immediately before the action. Resource readback below is deliberately
  // performed from this point so resources written by the selected action aren't captured after
  // their contents have changed.
  m_pDriver->ReplayLog(0, eventId, eReplay_WithoutDraw);

  snapshot.eventId = eventId;
  snapshot.lastEventId = eventId;
  snapshot.selectedEventIds = {eventId};
  snapshot.renderState = m_pDriver->m_RenderState;
  snapshot.firstSubpass = snapshot.lastSubpass = snapshot.renderState.subpass;
  snapshot.actionStates[eventId] = snapshot.renderState;
  snapshot.actionEvents = action->events;

  bool hasActionChunk = false;
  for(const APIEvent &apiEvent : snapshot.actionEvents)
  {
    if(apiEvent.eventId == eventId && apiEvent.chunkIndex != APIEvent::NoChunk)
    {
      hasActionChunk = true;
      break;
    }
  }

  if(!hasActionChunk)
    return RDResult(ResultCode::DataNotAvailable,
                    StringFormat::Fmt("Action %u has no serialised API chunk", eventId));

  // Static reflection identifies ordinary descriptors, while shader feedback identifies the
  // elements actually accessed through dynamically indexed descriptor arrays. Feedback executes
  // the action, so replay back to immediately before it before taking any resource snapshots.
  if(fetchFeedback &&
     action->flags & (ActionFlags::Drawcall | ActionFlags::MeshDispatch | ActionFlags::Dispatch))
  {
    FetchShaderFeedback(eventId);
    m_pDriver->ReplayLog(0, eventId, eReplay_WithoutDraw);
    snapshot.renderState = m_pDriver->m_RenderState;
    snapshot.firstSubpass = snapshot.lastSubpass = snapshot.renderState.subpass;
    snapshot.actionStates[eventId] = snapshot.renderState;
  }

  const rdcarray<DescriptorAccess> descriptorAccess = GetDescriptorAccess(eventId);
  bool dynamicDescriptorFeedback = false;
  auto feedback = m_BindlessFeedback.find(eventId);
  if(feedback != m_BindlessFeedback.end())
    dynamicDescriptorFeedback = feedback->second.valid;

  std::map<ResourceId, std::set<uint32_t>> usedDescriptorSlots;
  const bool drawDescriptors =
      bool(action->flags & (ActionFlags::Drawcall | ActionFlags::MeshDispatch));
  for(const DescriptorAccess &access : descriptorAccess)
  {
    if(access.staticallyUnused || access.descriptorStore == ResourceId())
      continue;
    if(drawDescriptors && access.stage == ShaderStage::Compute)
      continue;
    if(!drawDescriptors && action->flags & ActionFlags::Dispatch &&
       access.stage != ShaderStage::Compute)
      continue;

    if(access.descriptorStore == m_pDriver->GetPushConstantCommandBuffer())
    {
      snapshot.usesPushConstants = true;
      continue;
    }

    auto descriptorState = m_pDriver->m_DescriptorSetState.find(access.descriptorStore);
    if(descriptorState == m_pDriver->m_DescriptorSetState.end())
      continue;

    auto layout = m_pDriver->m_CreationInfo.m_DescSetLayout.find(descriptorState->second.layout);
    if(layout == m_pDriver->m_CreationInfo.m_DescSetLayout.end() ||
       access.byteOffset < layout->second.inlineByteSize)
      continue;

    const uint32_t slot = access.byteOffset - layout->second.inlineByteSize;
    usedDescriptorSlots[access.descriptorStore].insert(slot);
  }

  rdcarray<ResourceId> descriptorSetIds;
  auto addDescriptorSets = [&descriptorSetIds](const VulkanStatePipeline &pipe) {
    for(const VulkanStatePipeline::DescriptorAndOffsets &binding : pipe.descSets)
    {
      if(binding.descSet != ResourceId() && descriptorSetIds.indexOf(binding.descSet) < 0)
        descriptorSetIds.push_back(binding.descSet);
    }
  };

  if(action->flags & (ActionFlags::Drawcall | ActionFlags::MeshDispatch))
  {
    addDescriptorSets(snapshot.renderState.graphics);
  }
  else if(action->flags & ActionFlags::Dispatch)
  {
    // Dispatch covers compute and ray-tracing dispatches. Resource usage below will still limit
    // buffer/image snapshots to resources actually used by this event.
    addDescriptorSets(snapshot.renderState.compute);
    addDescriptorSets(snapshot.renderState.rt);
  }

  for(ResourceId descriptorSet : descriptorSetIds)
  {
    auto descriptorIt = m_pDriver->m_DescriptorSetState.find(descriptorSet);
    if(descriptorIt == m_pDriver->m_DescriptorSetState.end())
      return RDResult(ResultCode::DataNotAvailable,
                      StringFormat::Fmt("Descriptor set %s has no replay state",
                                        ToStr(descriptorSet).c_str()));

    ActionSnapshotDescriptors descriptors;
    descriptors.id = descriptorSet;

    DescriptorSetSlot *slots = NULL;
    uint32_t slotCount = 0;
    byte *inlineData = NULL;
    size_t inlineSize = 0;
    descriptorIt->second.data.copy(slots, slotCount, inlineData, inlineSize);

    descriptors.slots.assign(slots, slotCount);
    descriptors.inlineData.assign(inlineData, inlineSize);

    delete[] slots;
    FreeAlignedBuffer(inlineData);

    std::set<uint32_t> &usedSlots = usedDescriptorSlots[descriptorSet];

    // If dynamic feedback couldn't run, retain whole array bindings. Static reflection omits
    // arrays because it cannot know their runtime index, while still giving exact slots for
    // ordinary bindings.
    if(!dynamicDescriptorFeedback)
    {
      auto layout =
          m_pDriver->m_CreationInfo.m_DescSetLayout.find(descriptorIt->second.layout);
      if(layout != m_pDriver->m_CreationInfo.m_DescSetLayout.end())
      {
        for(const DescSetLayout::Binding &binding : layout->second.bindings)
        {
          uint32_t count = binding.descriptorCount;
          if(binding.variableSize)
            count = descriptorIt->second.data.variableDescriptorCount;

          if(count <= 1 || binding.layoutDescType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            continue;

          for(uint32_t element = 0; element < count; ++element)
            if(binding.elemOffset + element < descriptors.slots.size())
              usedSlots.insert(binding.elemOffset + element);
        }
      }
    }

    for(uint32_t slot = 0; slot < descriptors.slots.size(); ++slot)
    {
      if(usedSlots.find(slot) == usedSlots.end())
      {
        descriptors.slots[slot].resource = ResourceId();
        descriptors.slots[slot].sampler = ResourceId();
      }
    }

    snapshot.descriptorSets.push_back(std::move(descriptors));
  }

  std::set<ResourceId> descriptorResources;
  for(const ActionSnapshotDescriptors &descriptors : snapshot.descriptorSets)
  {
    for(const DescriptorSetSlot &slot : descriptors.slots)
    {
      if(slot.resource != ResourceId())
      {
        descriptorResources.insert(slot.resource);
        auto imageView = m_pDriver->m_CreationInfo.m_ImageView.find(slot.resource);
        if(imageView != m_pDriver->m_CreationInfo.m_ImageView.end())
          descriptorResources.insert(imageView->second.image);
        auto bufferView = m_pDriver->m_CreationInfo.m_BufferView.find(slot.resource);
        if(bufferView != m_pDriver->m_CreationInfo.m_BufferView.end())
          descriptorResources.insert(bufferView->second.buffer);
      }
      if(slot.sampler != ResourceId())
        descriptorResources.insert(slot.sampler);
    }
  }

  rdcarray<ResourceId> resourceIds;

  // Resource usage is generated after descriptor resolution, so it includes shader-visible
  // buffers/images as well as fixed-function inputs, attachments and indirect arguments.
  for(const auto &resourceUse : m_pDriver->m_ResourceUses)
  {
    for(const EventUsage &use : resourceUse.second)
    {
      if(use.eventId == eventId)
      {
        const bool shaderResource =
            (use.usage >= ResourceUsage::VS_Constants &&
             use.usage <= ResourceUsage::All_Constants) ||
            (use.usage >= ResourceUsage::VS_Resource &&
             use.usage <= ResourceUsage::All_Resource) ||
            (use.usage >= ResourceUsage::VS_RWResource &&
             use.usage <= ResourceUsage::All_RWResource);
        if(shaderResource && descriptorResources.find(resourceUse.first) == descriptorResources.end())
          continue;

        resourceIds.push_back(resourceUse.first);
        break;
      }
    }
  }

  // Be conservative for framebuffer attachments. They should already be in m_ResourceUses, but
  // retaining them explicitly avoids an incomplete snapshot if usage generation was unavailable
  // for an extension path.
  for(ResourceId viewId : snapshot.renderState.GetFramebufferAttachments())
  {
    if(viewId == ResourceId())
      continue;

    auto viewIt = m_pDriver->m_CreationInfo.m_ImageView.find(viewId);
    if(viewIt == m_pDriver->m_CreationInfo.m_ImageView.end())
    {
      return RDResult(ResultCode::DataNotAvailable,
                      StringFormat::Fmt("Framebuffer attachment view %s is unavailable at event %u",
                                        ToStr(viewId).c_str(), eventId));
    }

    const ResourceId imageId = viewIt->second.image;
    if(imageId != ResourceId() && resourceIds.indexOf(imageId) < 0)
      resourceIds.push_back(imageId);
  }

  const uint64_t MaxSnapshotBytes = ActionSnapshotByteLimit();
  uint64_t estimatedBytes = 0;

  for(ResourceId id : resourceIds)
  {
    auto bufferIt = m_pDriver->m_CreationInfo.m_Buffer.find(id);
    auto imageIt = m_pDriver->m_CreationInfo.m_Image.find(id);

    if(m_pDriver->m_CreationInfo.m_AccelerationStructure.find(id) !=
       m_pDriver->m_CreationInfo.m_AccelerationStructure.end())
    {
      return RDResult(ResultCode::APIUnsupported,
                      StringFormat::Fmt("Action %u uses acceleration structure %s", eventId,
                                        ToStr(id).c_str()));
    }

    if(bufferIt == m_pDriver->m_CreationInfo.m_Buffer.end() &&
       imageIt == m_pDriver->m_CreationInfo.m_Image.end())
      continue;

    ActionSnapshotResource resource;
    resource.id = id;

    VkResourceRecord *record = m_pDriver->GetResourceManager()->GetResourceRecord(id);
    if(record && record->resInfo && record->resInfo->IsSparse())
      return RDResult(ResultCode::APIUnsupported,
                      StringFormat::Fmt("Action %u uses sparse resource %s", eventId,
                                        ToStr(id).c_str()));

    for(const EventUsage &use : m_pDriver->m_ResourceUses[id])
    {
      if(use.eventId == eventId && resource.usages.indexOf(use.usage) < 0)
        resource.usages.push_back(use.usage);
    }

    if(bufferIt != m_pDriver->m_CreationInfo.m_Buffer.end())
    {
      if(bufferIt->second.external)
        return RDResult(ResultCode::APIUnsupported,
                        StringFormat::Fmt("Action %u uses external buffer %s", eventId,
                                          ToStr(id).c_str()));

      resource.isBuffer = true;
      if(bufferIt->second.size > MaxSnapshotBytes - estimatedBytes)
        estimatedBytes = MaxSnapshotBytes + 1;
      else
        estimatedBytes += bufferIt->second.size;
    }
    else
    {
      if(imageIt->second.external)
        return RDResult(ResultCode::APIUnsupported,
                        StringFormat::Fmt("Action %u uses external image %s", eventId,
                                          ToStr(id).c_str()));

      if(GetYUVPlaneCount(imageIt->second.format) > 1)
        return RDResult(ResultCode::APIUnsupported,
                        StringFormat::Fmt("Action %u uses planar image %s", eventId,
                                          ToStr(id).c_str()));

      const uint64_t imageBytes = GetTexture(id).byteSize;
      if(imageBytes > MaxSnapshotBytes - estimatedBytes)
        estimatedBytes = MaxSnapshotBytes + 1;
      else
        estimatedBytes += imageBytes;

      LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(id);
      if(!imageState || !imageState->isMemoryBound)
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Image %s has no bound memory at event %u",
                                          ToStr(id).c_str(), eventId));

      resource.imageState = *imageState;
    }

    if(estimatedBytes > MaxSnapshotBytes)
    {
      return RDResult(
          ResultCode::OutOfMemory,
          StringFormat::Fmt("Action %u needs at least %llu MiB of resource snapshots; the "
                            "exporter is limited to %llu MiB. Adjust "
                            "Vulkan.ActionExport.MaxSnapshotMiB to raise the limit",
                            eventId, estimatedBytes / (1024ULL * 1024ULL),
                            MaxSnapshotBytes / (1024ULL * 1024ULL)));
    }

    snapshot.resources.push_back(resource);
  }

  if(!captureContents)
    return ResultCode::Succeeded;

  for(ActionSnapshotResource &resource : snapshot.resources)
  {
    if(resource.isBuffer)
    {
      const VulkanCreationInfo::Buffer &buffer =
          m_pDriver->m_CreationInfo.m_Buffer[resource.id];
      const uint64_t expectedSize = buffer.size;
      bytebuf bufferData;
      GetBufferData(resource.id, 0, 0, bufferData);

      if(expectedSize > 0 && bufferData.size() != expectedSize)
      {
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Could not snapshot all of buffer %s (%llu of %llu bytes)",
                                          ToStr(resource.id).c_str(),
                                          (uint64_t)bufferData.size(), expectedSize));
      }

      if(buffer.boundMemory == ResourceId())
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s has no tracked memory binding",
                                          ToStr(resource.id).c_str()));

      auto memoryIt = m_pDriver->m_CreationInfo.m_Memory.find(buffer.boundMemory);
      if(memoryIt == m_pDriver->m_CreationInfo.m_Memory.end())
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s refers to unknown memory %s",
                                          ToStr(resource.id).c_str(),
                                          ToStr(buffer.boundMemory).c_str()));

      const uint64_t memorySize = memoryIt->second.wholeMemBufSize;
      if(buffer.memoryOffset > memorySize || bufferData.size() > memorySize - buffer.memoryOffset)
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s range [%llu, %llu) exceeds memory %s size %llu",
                                          ToStr(resource.id).c_str(), buffer.memoryOffset,
                                          buffer.memoryOffset + bufferData.size(),
                                          ToStr(buffer.boundMemory).c_str(), memorySize));

      ActionSnapshotMemory *memory = NULL;
      for(ActionSnapshotMemory &candidate : snapshot.memories)
      {
        if(candidate.id == buffer.boundMemory)
        {
          memory = &candidate;
          break;
        }
      }

      if(memory == NULL)
      {
        if(memorySize > MaxSnapshotBytes - snapshot.totalBytes)
          return ActionSnapshotLimitExceeded("Backing memory snapshots", MaxSnapshotBytes);

        ActionSnapshotMemory newMemory;
        newMemory.id = buffer.boundMemory;
        newMemory.initialContents.resize((size_t)memorySize);
        if(memorySize > 0)
          memset(newMemory.initialContents.data(), 0, (size_t)memorySize);
        snapshot.memories.push_back(std::move(newMemory));
        memory = &snapshot.memories.back();
        snapshot.totalBytes += memorySize;
      }

      if(!bufferData.empty())
        memcpy(memory->initialContents.data() + buffer.memoryOffset, bufferData.data(),
               bufferData.size());
      continue;
    }

    // GetTextureData() looks up and locks this image state again. Keep this lock's lifetime
    // limited to copying the state so the non-recursive image-state spinlock isn't re-entered.
    {
      LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(resource.id);
      if(!imageState || !imageState->isMemoryBound)
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Image %s has no bound state at event %u",
                                          ToStr(resource.id).c_str(), eventId));
      resource.imageState = *imageState;
    }

    const VulkanCreationInfo::Image &image = m_pDriver->m_CreationInfo.m_Image[resource.id];
    GetTextureDataParams params;

    for(uint32_t mip = 0; mip < image.mipLevels; ++mip)
    {
      for(uint32_t slice = 0; slice < image.arrayLayers; ++slice)
      {
        for(uint32_t sample = 0; sample < RDCMAX(1U, (uint32_t)image.samples); ++sample)
        {
          ActionSnapshotSubresource sub;
          sub.subresource = Subresource(mip, slice, sample);
          if(resource.partialImageContents &&
             resource.requiredSubresources.indexOf(sub.subresource) < 0)
            continue;
          GetTextureData(resource.id, sub.subresource, params, sub.data);

          if(sub.data.empty())
          {
            return RDResult(ResultCode::DataNotAvailable,
                            StringFormat::Fmt("Could not snapshot image %s subresource %u/%u/%u",
                                              ToStr(resource.id).c_str(), mip, slice, sample));
          }

          snapshot.totalBytes += sub.data.size();
          if(snapshot.totalBytes > MaxSnapshotBytes)
          {
            return ActionSnapshotLimitExceeded("Resource snapshots", MaxSnapshotBytes);
          }

          resource.subresources.push_back(std::move(sub));
        }
      }
    }

    uint64_t unpackedSize = 0;
    for(const ActionSnapshotSubresource &sub : resource.subresources)
      unpackedSize += sub.data.size();

    RDResult packResult = PackImageInitialContents(resource);
    if(packResult != ResultCode::Succeeded)
      return packResult;

    snapshot.totalBytes -= unpackedSize;
    snapshot.totalBytes += resource.initialContents.size();
    if(snapshot.totalBytes > MaxSnapshotBytes)
      return ActionSnapshotLimitExceeded("Packed initial contents", MaxSnapshotBytes);

    resource.subresources.clear();
  }

  return ResultCode::Succeeded;
}

RDResult VulkanReplay::AddActionSnapshotResource(uint32_t eventId, ResourceId id,
                                                 SingleActionSnapshot &snapshot)
{
  for(const ActionSnapshotResource &resource : snapshot.resources)
    if(resource.id == id)
      return ResultCode::Succeeded;

  if(m_pDriver->m_CreationInfo.m_AccelerationStructure.find(id) !=
     m_pDriver->m_CreationInfo.m_AccelerationStructure.end())
    return RDResult(ResultCode::APIUnsupported,
                    StringFormat::Fmt("Action range uses acceleration structure %s",
                                      ToStr(id).c_str()));

  auto bufferIt = m_pDriver->m_CreationInfo.m_Buffer.find(id);
  auto imageIt = m_pDriver->m_CreationInfo.m_Image.find(id);
  if(bufferIt == m_pDriver->m_CreationInfo.m_Buffer.end() &&
     imageIt == m_pDriver->m_CreationInfo.m_Image.end())
    return ResultCode::Succeeded;

  VkResourceRecord *record = m_pDriver->GetResourceManager()->GetResourceRecord(id);
  if(record && record->resInfo && record->resInfo->IsSparse())
    return RDResult(ResultCode::APIUnsupported,
                    StringFormat::Fmt("Action range uses sparse resource %s", ToStr(id).c_str()));

  ActionSnapshotResource resource;
  resource.id = id;
  if(bufferIt != m_pDriver->m_CreationInfo.m_Buffer.end())
  {
    if(bufferIt->second.external)
      return RDResult(ResultCode::APIUnsupported,
                      StringFormat::Fmt("Action range uses external buffer %s",
                                        ToStr(id).c_str()));
    resource.isBuffer = true;
  }
  else
  {
    if(imageIt->second.external)
      return RDResult(ResultCode::APIUnsupported,
                      StringFormat::Fmt("Action range uses external image %s", ToStr(id).c_str()));
    if(GetYUVPlaneCount(imageIt->second.format) > 1)
      return RDResult(ResultCode::APIUnsupported,
                      StringFormat::Fmt("Action range uses planar image %s", ToStr(id).c_str()));

    LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(id);
    if(!imageState || !imageState->isMemoryBound)
      return RDResult(ResultCode::DataNotAvailable,
                      StringFormat::Fmt("Image %s has no bound state at event %u",
                                        ToStr(id).c_str(), eventId));
    resource.imageState = *imageState;
  }

  snapshot.resources.push_back(std::move(resource));
  return ResultCode::Succeeded;
}

RDResult VulkanReplay::CaptureActionSnapshotResources(uint32_t eventId,
                                                      SingleActionSnapshot &snapshot)
{
  const uint64_t MaxSnapshotBytes = ActionSnapshotByteLimit();

  for(ActionSnapshotResource &resource : snapshot.resources)
  {
    if(resource.isBuffer)
    {
      const VulkanCreationInfo::Buffer &buffer = m_pDriver->m_CreationInfo.m_Buffer[resource.id];
      if(buffer.boundMemory == ResourceId())
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s has no tracked memory binding",
                                          ToStr(resource.id).c_str()));

      auto memoryIt = m_pDriver->m_CreationInfo.m_Memory.find(buffer.boundMemory);
      if(memoryIt == m_pDriver->m_CreationInfo.m_Memory.end())
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s refers to unknown memory %s",
                                          ToStr(resource.id).c_str(),
                                          ToStr(buffer.boundMemory).c_str()));

      const uint64_t memorySize = memoryIt->second.wholeMemBufSize;
      if(buffer.memoryOffset > memorySize || buffer.size > memorySize - buffer.memoryOffset)
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Buffer %s exceeds its backing memory",
                                          ToStr(resource.id).c_str()));

      ActionSnapshotMemory *memory = NULL;
      for(ActionSnapshotMemory &candidate : snapshot.memories)
        if(candidate.id == buffer.boundMemory)
        {
          memory = &candidate;
          break;
        }

      if(memory == NULL)
      {
        if(memorySize > MaxSnapshotBytes - snapshot.totalBytes)
          return ActionSnapshotLimitExceeded("Backing memory snapshots", MaxSnapshotBytes);

        ActionSnapshotMemory newMemory;
        newMemory.id = buffer.boundMemory;
        newMemory.initialContents.resize((size_t)memorySize);
        if(memorySize > 0)
          memset(newMemory.initialContents.data(), 0, (size_t)memorySize);
        snapshot.memories.push_back(std::move(newMemory));
        memory = &snapshot.memories.back();
        snapshot.totalBytes += memorySize;
      }

      if(resource.requiredBufferRanges.empty())
      {
        bytebuf bufferData;
        GetBufferData(resource.id, 0, 0, bufferData);
        if(buffer.size > 0 && bufferData.size() != buffer.size)
          return RDResult(ResultCode::DataNotAvailable,
                          StringFormat::Fmt("Could not snapshot all of buffer %s at event %u",
                                            ToStr(resource.id).c_str(), eventId));
        if(!bufferData.empty())
          memcpy(memory->initialContents.data() + buffer.memoryOffset, bufferData.data(),
                 bufferData.size());
      }
      else
      {
        for(const rdcpair<uint64_t, uint64_t> &range : resource.requiredBufferRanges)
        {
          bytebuf bufferData;
          GetBufferData(resource.id, range.first, range.second, bufferData);
          if(bufferData.size() != range.second)
            return RDResult(ResultCode::DataNotAvailable,
                            StringFormat::Fmt("Could not snapshot buffer %s range [%llu, %llu)",
                                              ToStr(resource.id).c_str(), range.first,
                                              range.first + range.second));
          memcpy(memory->initialContents.data() + buffer.memoryOffset + range.first,
                 bufferData.data(), bufferData.size());
        }
      }
      continue;
    }

    // GetTextureData() looks up and locks this image state again. Release the snapshot lookup
    // lock before starting any texture readback to avoid self-deadlocking the replay thread.
    {
      LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(resource.id);
      if(!imageState || !imageState->isMemoryBound)
        return RDResult(ResultCode::DataNotAvailable,
                        StringFormat::Fmt("Image %s has no bound state at event %u",
                                          ToStr(resource.id).c_str(), eventId));
      resource.imageState = *imageState;
    }

    const VulkanCreationInfo::Image &image = m_pDriver->m_CreationInfo.m_Image[resource.id];
    GetTextureDataParams params;

    for(uint32_t mip = 0; mip < image.mipLevels; ++mip)
      for(uint32_t slice = 0; slice < image.arrayLayers; ++slice)
        for(uint32_t sample = 0; sample < RDCMAX(1U, (uint32_t)image.samples); ++sample)
        {
          ActionSnapshotSubresource sub;
          sub.subresource = Subresource(mip, slice, sample);
          if(resource.partialImageContents &&
             resource.requiredSubresources.indexOf(sub.subresource) < 0)
            continue;
          GetTextureData(resource.id, sub.subresource, params, sub.data);
          if(sub.data.empty())
            return RDResult(ResultCode::DataNotAvailable,
                            StringFormat::Fmt("Could not snapshot image %s subresource %u/%u/%u",
                                              ToStr(resource.id).c_str(), mip, slice, sample));

          snapshot.totalBytes += sub.data.size();
          if(snapshot.totalBytes > MaxSnapshotBytes)
            return ActionSnapshotLimitExceeded("Resource snapshots", MaxSnapshotBytes);
          resource.subresources.push_back(std::move(sub));
        }

    uint64_t unpackedSize = 0;
    for(const ActionSnapshotSubresource &sub : resource.subresources)
      unpackedSize += sub.data.size();

    RDResult packResult = PackImageInitialContents(resource);
    if(packResult != ResultCode::Succeeded)
      return packResult;

    snapshot.totalBytes -= unpackedSize;
    snapshot.totalBytes += resource.initialContents.size();
    if(snapshot.totalBytes > MaxSnapshotBytes)
      return ActionSnapshotLimitExceeded("Packed initial contents", MaxSnapshotBytes);
    resource.subresources.clear();
  }

  return ResultCode::Succeeded;
}

RDResult VulkanReplay::PackImageInitialContents(ActionSnapshotResource &resource)
{
  const auto imageIt = m_pDriver->m_CreationInfo.m_Image.find(resource.id);
  if(imageIt == m_pDriver->m_CreationInfo.m_Image.end())
    return RDResult(ResultCode::InvalidParameter, "Cannot pack an unknown Vulkan image");

  const VulkanCreationInfo::Image &image = imageIt->second;

  // Native Vulkan initial contents place each plane in a separately aligned region. The generic
  // GetTextureData path returns planar data in a different packed representation, so keep this
  // explicit until plane-by-plane readback is added.
  if(GetYUVPlaneCount(image.format) > 1)
    return RDResult(ResultCode::APIUnsupported,
                    StringFormat::Fmt("Planar image %s is not supported by action export yet",
                                      ToStr(resource.id).c_str()));

  size_t alignment = 4;
  if(IsBlockFormat(image.format))
    alignment = (size_t)GetByteSize(1, 1, 1, image.format, 0);

  const uint32_t sampleCount = RDCMAX(1U, (uint32_t)image.samples);

  // This order matches Prepare_InitialState: array layer first (with MSAA samples expanded as
  // adjacent layers), then mip level. Single-sample depth/stencil readbacks must be deinterleaved
  // into separate planes; multisample initial contents use the interleaved compute-copy layout.
  for(uint32_t slice = 0; slice < image.arrayLayers; ++slice)
  {
    for(uint32_t sample = 0; sample < sampleCount; ++sample)
    {
      for(uint32_t mip = 0; mip < image.mipLevels; ++mip)
      {
        const ActionSnapshotSubresource *found = NULL;
        for(const ActionSnapshotSubresource &sub : resource.subresources)
        {
          if(sub.subresource.mip == mip && sub.subresource.slice == slice &&
             sub.subresource.sample == sample)
          {
            found = &sub;
            break;
          }
        }

        size_t contentsSize = (size_t)GetByteSize(image.extent.width, image.extent.height,
                                                  image.extent.depth, image.format, mip);

        if(sampleCount == 1)
        {
          const VkFormat depthFormat = GetDepthOnlyFormat(image.format);
          if(depthFormat != image.format)
          {
            contentsSize = (size_t)GetByteSize(image.extent.width, image.extent.height,
                                               image.extent.depth, depthFormat, mip);
            contentsSize = AlignUp(contentsSize, alignment);
            contentsSize += (size_t)GetByteSize(image.extent.width, image.extent.height,
                                                image.extent.depth, VK_FORMAT_S8_UINT, mip);
          }
        }

        resource.initialContents.resize(AlignUp(resource.initialContents.size(), alignment));
        if(found == NULL)
        {
          if(!resource.partialImageContents)
            return RDResult(ResultCode::DataNotAvailable,
                            StringFormat::Fmt("Image %s is missing subresource %u/%u/%u",
                                              ToStr(resource.id).c_str(), mip, slice, sample));

          resource.initialContents.resize(resource.initialContents.size() + contentsSize);
          continue;
        }

        if(sampleCount == 1 && IsDepthAndStencilFormat(image.format))
        {
          const size_t pixelCount = (size_t)GetByteSize(image.extent.width, image.extent.height,
                                                       image.extent.depth, VK_FORMAT_S8_UINT, mip);
          RDResult result = AppendDepthStencilInitialContents(image.format, pixelCount, found->data,
                                                               resource.initialContents);
          if(result != ResultCode::Succeeded)
            return result;
          continue;
        }

        if(found->data.size() < contentsSize)
          return RDResult(ResultCode::DataNotAvailable,
                          StringFormat::Fmt("Image %s subresource %u/%u/%u has %llu of %llu bytes",
                                            ToStr(resource.id).c_str(), mip, slice, sample,
                                            (uint64_t)found->data.size(), (uint64_t)contentsSize));

        resource.initialContents.append(found->data.data(), contentsSize);
      }
    }
  }

  return ResultCode::Succeeded;
}

RDResult VulkanReplay::WriteSingleActionCapture(const SingleActionSnapshot &snapshot,
                                                const rdcstr &path)
{
  SDFile *source = m_pDriver->GetStructuredFile();
  if(source == NULL || source->chunks.empty())
    return RDResult(ResultCode::DataNotAvailable, "The source capture has no structured chunks");

  const ActionDescription *selectedAction = m_pDriver->GetAction(snapshot.eventId);
  const ActionDescription *lastSelectedAction = m_pDriver->GetAction(snapshot.lastEventId);
  if(selectedAction == NULL || lastSelectedAction == NULL)
    return RDResult(ResultCode::DataNotAvailable, "The selected action range is no longer available");

  std::set<uint32_t> selectedEvents(snapshot.selectedEventIds.begin(),
                                    snapshot.selectedEventIds.end());
  if(selectedEvents.empty())
    selectedEvents.insert(snapshot.eventId);

  const ActionFlags firstWriterActions = ActionFlags::Drawcall | ActionFlags::MeshDispatch |
                                         ActionFlags::Dispatch | ActionFlags::Copy |
                                         ActionFlags::Resolve | ActionFlags::Clear;
  if(!(selectedAction->flags & firstWriterActions) || selectedAction->flags & ActionFlags::Indirect)
  {
    return RDResult(ResultCode::APIUnsupported,
                    "The physical writer supports direct Draw/MeshDispatch/Dispatch/Copy/Resolve/"
                    "Clear actions only");
  }

  const bool drawAction = !snapshot.commandRange &&
      bool(selectedAction->flags & (ActionFlags::Drawcall | ActionFlags::MeshDispatch));
  std::set<ResourceId> targetPipelines;
  std::map<ResourceId, uint32_t> targetPipelineSubpasses;
  if(drawAction)
  {
    for(const auto &state : snapshot.actionStates)
      if(state.second.graphics.pipeline != ResourceId())
      {
        targetPipelines.insert(state.second.graphics.pipeline);
        targetPipelineSubpasses[state.second.graphics.pipeline] = state.second.subpass;
      }
  }
  else if(selectedAction->flags & ActionFlags::Dispatch)
  {
    // Dispatch covers both compute dispatches and ray tracing dispatches.
    if(snapshot.renderState.compute.pipeline != ResourceId())
      targetPipelines.insert(snapshot.renderState.compute.pipeline);
    if(snapshot.renderState.rt.pipeline != ResourceId())
      targetPipelines.insert(snapshot.renderState.rt.pipeline);
  }
  std::set<ResourceId> targetDescriptorSets;
  for(const ActionSnapshotDescriptors &descriptors : snapshot.descriptorSets)
    if(descriptors.id != ResourceId())
      targetDescriptorSets.insert(descriptors.id);
  const bool classicRenderPass = drawAction && snapshot.renderState.GetRenderPass() != ResourceId();
  ResourceId lastCaptureId = classicRenderPass ? LastCaptureResourceId(*source) : ResourceId();
  const ResourceId syntheticRenderPass =
      classicRenderPass ? ResourceIDGen::GetNextCaptureID(lastCaptureId) : ResourceId();
  const ResourceId syntheticFramebuffer =
      classicRenderPass ? ResourceIDGen::GetNextCaptureID(syntheticRenderPass) : ResourceId();

  if(drawAction && !snapshot.renderState.ActiveRenderPass())
    return RDResult(ResultCode::APIDataCorrupted, "The selected draw has no active render pass");

  if(drawAction && !classicRenderPass &&
     (snapshot.renderState.dynamicRendering.flags &
      (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
    return RDResult(ResultCode::APIUnsupported,
                    "Suspended or resumed dynamic rendering is not supported yet");

  if(!snapshot.commandRange && !drawAction && snapshot.renderState.ActiveRenderPass())
  {
    return RDResult(
        ResultCode::APIUnsupported,
        "Non-draw action export currently requires an action outside a render pass");
  }

  size_t initialListIndex = ~size_t(0);
  size_t captureBeginIndex = ~size_t(0);

  for(size_t i = 0; i < source->chunks.size(); ++i)
  {
    const SystemChunk system = (SystemChunk)source->chunks[i]->metadata.chunkID;
    if(system == SystemChunk::InitialContentsList)
      initialListIndex = i;
    else if(system == SystemChunk::CaptureBegin)
      captureBeginIndex = i;
  }

  if(initialListIndex == ~size_t(0) || captureBeginIndex == ~size_t(0) ||
     initialListIndex >= captureBeginIndex)
  {
    return RDResult(ResultCode::APIDataCorrupted,
                    "Could not locate InitialContentsList and CaptureBegin in the source RDC");
  }

  std::set<uint32_t> discardedActionChunks;
  GatherDiscardedActionChunks(m_FrameRecord.actionList, selectedEvents, discardedActionChunks);

  std::set<uint32_t> requiredPassChunks;
  if(drawAction && !GatherRequiredPassBoundaryChunks(selectedAction, lastSelectedAction, *source,
                                                      requiredPassChunks))
    return RDResult(ResultCode::APIDataCorrupted,
                    "Could not locate the selected draw's render-pass boundaries");

  std::set<uint32_t> selectedChunks;
  for(const APIEvent &event : snapshot.actionEvents)
  {
    if(selectedEvents.find(event.eventId) != selectedEvents.end() &&
       event.chunkIndex != APIEvent::NoChunk)
      selectedChunks.insert(event.chunkIndex);
  }

  if(selectedChunks.empty())
    return RDResult(ResultCode::DataNotAvailable, "The selected action has no physical chunk");

  const uint32_t firstSelectedChunk = *selectedChunks.begin();
  const uint32_t lastSelectedChunk = *selectedChunks.rbegin();

  for(uint32_t chunkIndex : selectedChunks)
  {
    if(chunkIndex <= captureBeginIndex || chunkIndex >= source->chunks.size())
      return RDResult(ResultCode::APIDataCorrupted,
                      "The selected action chunk is outside the frame command stream");
  }

  if(HasSharedActionChunk(m_FrameRecord.actionList, selectedEvents, selectedChunks))
    return RDResult(ResultCode::APIUnsupported,
                    "The selected command chunk is executed by more than one action instance");

  std::set<ResourceId> selectedRecordingCommandBuffers;
  for(uint32_t chunkIndex : selectedChunks)
  {
    SDObject *commandBuffer = source->chunks[chunkIndex]->FindChild("commandBuffer");
    if(commandBuffer && commandBuffer->AsResourceId() != ResourceId())
      selectedRecordingCommandBuffers.insert(commandBuffer->AsResourceId());
  }
  if(!snapshot.commandRange && selectedRecordingCommandBuffers.size() > 1)
    return RDResult(ResultCode::APIUnsupported,
                    "The selected range spans multiple recorded command buffers");

  std::set<uint32_t> requiredCommandBufferChunks;
  ResourceId targetCommandBuffer;
  ResourceId targetBakedCommandBuffer;
  std::set<ResourceId> retainedCommandBuffers;
  std::map<ResourceId, size_t> commandBufferLastChunks;
  std::map<size_t, ResourceId> requiredExecuteChunks;
  ResourceId submittedCommandBufferReference;
  size_t targetQueueSubmitChunk = ~size_t(0);
  if(!snapshot.commandRange)
  {
    if(!GatherRequiredCommandBufferChunks(*source, selectedChunks, requiredCommandBufferChunks,
                                          targetCommandBuffer, targetBakedCommandBuffer))
    {
      return RDResult(ResultCode::APIDataCorrupted,
                      "Could not locate the selected action's matching command-buffer begin/end");
    }

    retainedCommandBuffers.insert(targetCommandBuffer);
    commandBufferLastChunks[targetCommandBuffer] = lastSelectedChunk;

    ResourceId tracedCommandBuffer = targetCommandBuffer;
    ResourceId submittedBakedCommandBuffer = targetBakedCommandBuffer;
    for(uint32_t depth = 0; depth < 32 && targetQueueSubmitChunk == ~size_t(0); ++depth)
    {
      for(size_t i = captureBeginIndex + 1; i < source->chunks.size(); ++i)
      {
        if(!IsQueueSubmitChunk(source->chunks[i]->metadata.chunkID))
          continue;

        ResourceId submitReference = submittedBakedCommandBuffer;
        SDChunk *candidate = source->chunks[i]->Duplicate();
        bool containsTarget = PatchQueueSubmitForCommandBuffer(candidate, submitReference);
        delete candidate;
        if(!containsTarget && tracedCommandBuffer != submittedBakedCommandBuffer)
        {
          submitReference = tracedCommandBuffer;
          candidate = source->chunks[i]->Duplicate();
          containsTarget = PatchQueueSubmitForCommandBuffer(candidate, submitReference);
          delete candidate;
        }
        if(containsTarget)
        {
          targetQueueSubmitChunk = i;
          submittedCommandBufferReference = submitReference;
          break;
        }
      }

      if(targetQueueSubmitChunk != ~size_t(0))
        break;

      bool foundParent = false;
      for(size_t i = captureBeginIndex + 1; i < source->chunks.size(); ++i)
      {
        SDChunk *chunk = source->chunks[i];
        if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkCmdExecuteCommands)
          continue;

        ResourceId executeReference = submittedBakedCommandBuffer;
        SDChunk *candidate = chunk->Duplicate();
        bool executesTarget = PatchExecuteCommandsForCommandBuffer(candidate, executeReference);
        delete candidate;
        if(!executesTarget && tracedCommandBuffer != submittedBakedCommandBuffer)
        {
          executeReference = tracedCommandBuffer;
          candidate = chunk->Duplicate();
          executesTarget = PatchExecuteCommandsForCommandBuffer(candidate, executeReference);
          delete candidate;
        }
        if(!executesTarget)
          continue;

        SDObject *parent = chunk->FindChild("commandBuffer");
        if(parent == NULL || parent->AsResourceId() == ResourceId() ||
           retainedCommandBuffers.find(parent->AsResourceId()) != retainedCommandBuffers.end())
          continue;

        ResourceId parentBakedCommandBuffer;
        if(!GatherCommandBufferRecording(*source, parent->AsResourceId(), i,
                                         requiredCommandBufferChunks, parentBakedCommandBuffer))
        {
          return RDResult(ResultCode::APIDataCorrupted,
                          "Could not locate a parent command-buffer recording for the selected action");
        }

        requiredExecuteChunks[i] = executeReference;
        requiredCommandBufferChunks.insert((uint32_t)i);
        retainedCommandBuffers.insert(parent->AsResourceId());
        commandBufferLastChunks[parent->AsResourceId()] = i;
        tracedCommandBuffer = parent->AsResourceId();
        submittedBakedCommandBuffer = parentBakedCommandBuffer;
        foundParent = true;
        break;
      }

      if(!foundParent)
        break;
    }

    if(targetQueueSubmitChunk == ~size_t(0))
    {
      return RDResult(ResultCode::APIDataCorrupted,
                      "Could not trace the selected action's command buffer to a queue submit");
    }
  }

  for(uint32_t chunkIndex : selectedChunks)
    discardedActionChunks.erase(chunkIndex);
  for(uint32_t chunkIndex : requiredPassChunks)
    discardedActionChunks.erase(chunkIndex);
  for(uint32_t chunkIndex : requiredCommandBufferChunks)
    discardedActionChunks.erase(chunkIndex);

  rdcarray<ResourceId> initialIds;
  for(const ActionSnapshotMemory &memory : snapshot.memories)
    initialIds.push_back(memory.id);
  for(const ActionSnapshotDescriptors &descriptors : snapshot.descriptorSets)
  {
    if(initialIds.indexOf(descriptors.id) < 0)
      initialIds.push_back(descriptors.id);
  }

  rdcarray<rdcpair<ResourceId, ImageState>> imageStates;
  for(const ActionSnapshotResource &resource : snapshot.resources)
  {
    if(!resource.isBuffer)
    {
      if(initialIds.indexOf(resource.id) < 0)
        initialIds.push_back(resource.id);
      imageStates.push_back({resource.id, resource.imageState});
    }
  }

  if(classicRenderPass)
  {
    const ResourceId renderPassId = snapshot.renderState.GetRenderPass();
    const ResourceId framebufferId = snapshot.renderState.GetFramebuffer();
    auto renderPassIt = m_pDriver->m_CreationInfo.m_RenderPass.find(renderPassId);
    auto framebufferIt = m_pDriver->m_CreationInfo.m_Framebuffer.find(framebufferId);

    if(renderPassIt == m_pDriver->m_CreationInfo.m_RenderPass.end() ||
       framebufferIt == m_pDriver->m_CreationInfo.m_Framebuffer.end())
      return RDResult(ResultCode::DataNotAvailable,
                      "The selected draw's render pass or framebuffer is unavailable");

    if(snapshot.renderState.subpass >= renderPassIt->second.subpasses.size())
      return RDResult(ResultCode::APIDataCorrupted,
                      "The selected draw has an invalid render-pass subpass index");

    if(framebufferIt->second.imageless)
      return RDResult(ResultCode::APIUnsupported,
                      "Imageless framebuffer draw export is not supported yet");

    if(renderPassIt->second.attachments.size() != framebufferIt->second.attachments.size())
      return RDResult(ResultCode::APIDataCorrupted,
                      "Render-pass and framebuffer attachment counts do not match");

    const size_t attachmentCount = renderPassIt->second.attachments.size();
    for(size_t i = 0; i < attachmentCount; ++i)
    {
      const ResourceId viewId = framebufferIt->second.attachments[i].createdView;
      auto viewIt = m_pDriver->m_CreationInfo.m_ImageView.find(viewId);
      if(viewIt == m_pDriver->m_CreationInfo.m_ImageView.end())
        return RDResult(ResultCode::DataNotAvailable,
                        "A framebuffer attachment view is unavailable");

      ImageState *state = NULL;
      for(rdcpair<ResourceId, ImageState> &imageState : imageStates)
      {
        if(imageState.first == viewIt->second.image)
        {
          state = &imageState.second;
          break;
        }
      }

      if(state == NULL)
        return RDResult(ResultCode::DataNotAvailable,
                        "A framebuffer attachment was not included in the action snapshot");

      const VulkanCreationInfo::RenderPass::Attachment &attachment =
          renderPassIt->second.attachments[i];
      ImageSubresourceRange range(viewIt->second.range);

      if(range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)
      {
        ImageSubresourceRange depthRange = range;
        depthRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        SetSnapshotImageLayout(*state, depthRange, attachment.initialLayout);
      }
      if(range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT)
      {
        ImageSubresourceRange stencilRange = range;
        stencilRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
        SetSnapshotImageLayout(*state, stencilRange, attachment.stencilInitialLayout);
      }
      if(range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)
        SetSnapshotImageLayout(*state, range, attachment.initialLayout);
    }
  }

  // Build a resource dependency closure for the retained command stream and generated snapshots.
  // ResourceDescription parents cover API ownership/derivation, while scanning each retained
  // initialisation chunk catches additional handles embedded in creation and update structures.
  std::set<ResourceId> retainedResources;
  for(ResourceId id : initialIds)
    if(id != ResourceId())
      retainedResources.insert(id);
  for(const ActionSnapshotResource &resource : snapshot.resources)
    retainedResources.insert(resource.id);
  for(const ActionSnapshotDescriptors &descriptors : snapshot.descriptorSets)
  {
    retainedResources.insert(descriptors.id);
    for(const DescriptorSetSlot &slot : descriptors.slots)
    {
      if(slot.resource != ResourceId())
        retainedResources.insert(slot.resource);
      if(slot.sampler != ResourceId())
        retainedResources.insert(slot.sampler);
    }
  }

  retainedResources.insert(targetPipelines.begin(), targetPipelines.end());
  if(snapshot.renderState.GetRenderPass() != ResourceId())
    retainedResources.insert(snapshot.renderState.GetRenderPass());
  if(snapshot.renderState.GetFramebuffer() != ResourceId())
    retainedResources.insert(snapshot.renderState.GetFramebuffer());
  for(ResourceId view : snapshot.renderState.GetFramebufferAttachments())
    if(view != ResourceId())
      retainedResources.insert(view);

  // Select only state writes which contribute to the state visible by the target action. Vulkan
  // state commands otherwise accumulate from vkBeginCommandBuffer and retain every overwritten
  // vertex/index buffer, push-constant upload, and shader-object bind.
  std::set<uint32_t> requiredStateChunks;
  std::set<uint32_t> requiredVertexBindings;
  if(drawAction)
  {
    if(!snapshot.renderState.vertexAttributes.empty())
    {
      for(const VkVertexInputAttributeDescription2EXT &attribute :
          snapshot.renderState.vertexAttributes)
        requiredVertexBindings.insert(attribute.binding);
    }
    else if(snapshot.renderState.graphics.pipeline != ResourceId())
    {
      auto pipeline =
          m_pDriver->m_CreationInfo.m_Pipeline.find(snapshot.renderState.graphics.pipeline);
      if(pipeline != m_pDriver->m_CreationInfo.m_Pipeline.end())
        for(const VulkanCreationInfo::Pipeline::Attribute &attribute : pipeline->second.vertexAttrs)
          requiredVertexBindings.insert(attribute.binding);
    }
  }

  std::set<uint32_t> unresolvedVertexBindings = requiredVertexBindings;
  bool unresolvedIndexBuffer = drawAction && bool(selectedAction->flags & ActionFlags::Indexed);

  std::set<uint32_t> unresolvedShaderStages;
  if(drawAction && snapshot.renderState.graphics.shaderObject)
  {
    for(uint32_t stage = 0; stage < NumShaderStages; ++stage)
      if(stage != (uint32_t)ShaderStage::Compute &&
         snapshot.renderState.shaderObjects[stage] != ResourceId())
        unresolvedShaderStages.insert(stage);
  }
  else if(selectedAction->flags & ActionFlags::Dispatch &&
          snapshot.renderState.compute.shaderObject &&
          snapshot.renderState.shaderObjects[(uint32_t)ShaderStage::Compute] != ResourceId())
  {
    unresolvedShaderStages.insert((uint32_t)ShaderStage::Compute);
  }

  VkShaderStageFlags unresolvedPushBytes[ARRAY_COUNT(snapshot.renderState.pushconsts)] = {};
  auto pushLayout = m_pDriver->m_CreationInfo.m_PipelineLayout.end();
  if(snapshot.usesPushConstants)
    pushLayout = m_pDriver->m_CreationInfo.m_PipelineLayout.find(snapshot.renderState.pushLayout);
  if(snapshot.usesPushConstants &&
     pushLayout != m_pDriver->m_CreationInfo.m_PipelineLayout.end())
  {
    for(const VkPushConstantRange &range : pushLayout->second.pushRanges)
      for(uint32_t byte = range.offset;
          byte < RDCMIN((uint32_t)ARRAY_COUNT(unresolvedPushBytes), range.offset + range.size);
          ++byte)
        unresolvedPushBytes[byte] |= range.stageFlags;
  }

  auto isOptimisedStateChunk = [](uint32_t chunkID) {
    return chunkID == (uint32_t)VulkanChunk::vkCmdBindVertexBuffers ||
           chunkID == (uint32_t)VulkanChunk::vkCmdBindVertexBuffers2 ||
           chunkID == (uint32_t)VulkanChunk::vkCmdBindIndexBuffer ||
           chunkID == (uint32_t)VulkanChunk::vkCmdBindIndexBuffer2 ||
           chunkID == (uint32_t)VulkanChunk::vkCmdPushConstants ||
           chunkID == (uint32_t)VulkanChunk::vkCmdPushConstants2 ||
           chunkID == (uint32_t)VulkanChunk::vkCmdBindShadersEXT;
  };

  // Reconstruct only the state visible by the first draw. State writes between selected draws are
  // retained verbatim below and must not replace the first draw's incoming bindings.
  for(size_t i = (size_t)firstSelectedChunk + 1; i-- > captureBeginIndex + 1;)
  {
    const SDChunk *chunk = source->chunks[i];
    if(!isOptimisedStateChunk(chunk->metadata.chunkID))
      continue;

    const SDObject *commandBuffer = chunk->FindChild("commandBuffer");
    if(commandBuffer == NULL || commandBuffer->AsResourceId() != targetCommandBuffer)
      continue;

    if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindVertexBuffers ||
       chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindVertexBuffers2)
    {
      const SDObject *first = chunk->FindChild("firstBinding");
      const SDObject *buffers = chunk->FindChild("pBuffers");
      if(first == NULL || buffers == NULL)
        continue;

      bool contributes = false;
      const uint32_t firstBinding = first->AsUInt32();
      for(uint32_t element = 0; element < buffers->NumChildren(); ++element)
      {
        const uint32_t binding = firstBinding + element;
        if(unresolvedVertexBindings.find(binding) == unresolvedVertexBindings.end() ||
           binding >= snapshot.renderState.vbuffers.size())
          continue;

        if(buffers->GetChild(element)->AsResourceId() ==
           snapshot.renderState.vbuffers[binding].buf)
        {
          unresolvedVertexBindings.erase(binding);
          contributes = true;
        }
      }
      if(contributes)
        requiredStateChunks.insert((uint32_t)i);
    }
    else if(unresolvedIndexBuffer &&
            (chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindIndexBuffer ||
             chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindIndexBuffer2))
    {
      const SDObject *buffer = chunk->FindChild("buffer");
      if(buffer && buffer->AsResourceId() == snapshot.renderState.ibuffer.buf)
      {
        requiredStateChunks.insert((uint32_t)i);
        unresolvedIndexBuffer = false;
      }
    }
    else if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindShadersEXT)
    {
      const SDObject *stages = chunk->FindChild("pStages");
      const SDObject *shaders = chunk->FindChild("pShaders");
      if(stages == NULL || shaders == NULL)
        continue;

      bool contributes = false;
      const size_t count = RDCMIN(stages->NumChildren(), shaders->NumChildren());
      for(size_t element = 0; element < count; ++element)
      {
        const int stage = StageIndex((VkShaderStageFlagBits)stages->GetChild(element)->AsUInt32());
        if(stage < 0 || unresolvedShaderStages.find((uint32_t)stage) == unresolvedShaderStages.end())
          continue;

        if(shaders->GetChild(element)->AsResourceId() == snapshot.renderState.shaderObjects[stage])
        {
          unresolvedShaderStages.erase((uint32_t)stage);
          contributes = true;
        }
      }
      if(contributes)
        requiredStateChunks.insert((uint32_t)i);
    }
    else
    {
      const SDObject *info = chunk->FindChild("PushConstantsInfo");
      const SDObject *stages = info ? info->FindChild("stageFlags") : chunk->FindChild("stageFlags");
      const SDObject *offset = info ? info->FindChild("offset") : chunk->FindChild("start");
      const SDObject *size = info ? info->FindChild("size") : chunk->FindChild("length");
      if(stages == NULL || offset == NULL || size == NULL)
        continue;

      const VkShaderStageFlags stageFlags = (VkShaderStageFlags)stages->AsUInt64();
      const uint32_t start = offset->AsUInt32();
      const uint32_t end = RDCMIN((uint32_t)ARRAY_COUNT(unresolvedPushBytes),
                                  start + size->AsUInt32());
      bool contributes = false;
      for(uint32_t byte = start; byte < end; ++byte)
      {
        const VkShaderStageFlags written = unresolvedPushBytes[byte] & stageFlags;
        if(written)
        {
          unresolvedPushBytes[byte] &= ~written;
          contributes = true;
        }
      }
      if(contributes)
        requiredStateChunks.insert((uint32_t)i);
    }
  }

  // Walk backwards between retained actions to remove viewport/scissor writes whose entire
  // index range is overwritten before it can be consumed. Keep partially overwritten commands
  // intact: an earlier multi-viewport write may still provide an untouched index.
  std::set<uint32_t> redundantViewportScissorChunks;
  std::set<uint32_t> overwrittenIndices[2];
  uint32_t previousStateChunk[2] = {};
  bool overwrittenCount[2] = {};
  auto resetViewportScissor = [&]() {
    for(uint32_t state = 0; state < 2; ++state)
    {
      overwrittenIndices[state].clear();
      previousStateChunk[state] = 0;
      overwrittenCount[state] = false;
    }
  };

  for(size_t i = (size_t)lastSelectedChunk + 1; i-- > captureBeginIndex + 1;)
  {
    const SDChunk *chunk = source->chunks[i];
    const SDObject *commandBuffer = chunk->FindChild("commandBuffer");
    if(commandBuffer == NULL || commandBuffer->AsResourceId() != targetCommandBuffer)
      continue;

    const uint32_t chunkID = chunk->metadata.chunkID;
    // Pipeline binds can invalidate dynamic state. Secondary execution and command-buffer
    // recording boundaries must also prevent state elimination across independent scopes.
    if(selectedChunks.find((uint32_t)i) != selectedChunks.end() ||
       chunkID == (uint32_t)VulkanChunk::vkCmdBindPipeline ||
       chunkID == (uint32_t)VulkanChunk::vkCmdExecuteCommands ||
       chunkID == (uint32_t)VulkanChunk::vkBeginCommandBuffer ||
       chunkID == (uint32_t)VulkanChunk::vkEndCommandBuffer)
    {
      resetViewportScissor();
      continue;
    }

    const bool viewport = chunkID == (uint32_t)VulkanChunk::vkCmdSetViewport ||
                          chunkID == (uint32_t)VulkanChunk::vkCmdSetViewportWithCount;
    const bool scissor = chunkID == (uint32_t)VulkanChunk::vkCmdSetScissor ||
                         chunkID == (uint32_t)VulkanChunk::vkCmdSetScissorWithCount;
    if(!viewport && !scissor)
      continue;

    const uint32_t state = viewport ? 0 : 1;
    const bool withCount = chunkID == (uint32_t)VulkanChunk::vkCmdSetViewportWithCount ||
                           chunkID == (uint32_t)VulkanChunk::vkCmdSetScissorWithCount;
    // Ordinary and WithCount commands have different count semantics. Be conservative when
    // the two forms are interleaved rather than treating one as a replacement for the other.
    if(previousStateChunk[state] != chunkID)
    {
      overwrittenIndices[state].clear();
      overwrittenCount[state] = false;
      previousStateChunk[state] = chunkID;
    }

    const SDObject *first = chunk->FindChild(viewport ? "firstViewport" : "firstScissor");
    const SDObject *count = chunk->FindChild(viewport ? "viewportCount" : "scissorCount");
    const SDObject *values = chunk->FindChild(viewport ? "pViewports" : "pScissors");
    if((!withCount && first == NULL) || count == NULL || values == NULL ||
       count->AsUInt32() != values->NumChildren())
    {
      overwrittenIndices[state].clear();
      overwrittenCount[state] = false;
      continue;
    }

    const uint32_t firstIndex = withCount ? 0 : first->AsUInt32();
    const uint32_t indexCount = count->AsUInt32();
    if(firstIndex > ~0U - indexCount)
    {
      overwrittenIndices[state].clear();
      overwrittenCount[state] = false;
      continue;
    }

    bool redundant = !withCount || overwrittenCount[state];
    for(uint32_t index = firstIndex; index < firstIndex + indexCount; ++index)
      if(overwrittenIndices[state].insert(index).second)
        redundant = false;
    if(withCount)
      overwrittenCount[state] = true;
    if(redundant)
      redundantViewportScissorChunks.insert((uint32_t)i);
  }

  auto retainedFrameChunk = [&](size_t chunkIndex) {
    const SDChunk *chunk = source->chunks[chunkIndex];
    if(snapshot.commandRange)
    {
      return snapshot.retainedChunks.find((uint32_t)chunkIndex) != snapshot.retainedChunks.end();
    }
    if(selectedChunks.find((uint32_t)chunkIndex) != selectedChunks.end() ||
       requiredPassChunks.find((uint32_t)chunkIndex) != requiredPassChunks.end() ||
       requiredCommandBufferChunks.find((uint32_t)chunkIndex) !=
           requiredCommandBufferChunks.end())
      return true;

    if(IsQueueSubmitChunk(chunk->metadata.chunkID))
      return chunkIndex == targetQueueSubmitChunk;

    const SDObject *commandBuffer = chunk->FindChild("commandBuffer");
    if(commandBuffer == NULL ||
       retainedCommandBuffers.find(commandBuffer->AsResourceId()) == retainedCommandBuffers.end())
      return false;

    // State recorded after the selected action cannot affect it. Pass/end-command-buffer chunks
    // are admitted above through their explicit required sets.
    auto lastChunk = commandBufferLastChunks.find(commandBuffer->AsResourceId());
    if(lastChunk == commandBufferLastChunks.end() || chunkIndex > lastChunk->second)
      return false;

    const bool discardedAction =
        discardedActionChunks.find((uint32_t)chunkIndex) != discardedActionChunks.end();
    if(discardedAction)
      return false;

    if(redundantViewportScissorChunks.find((uint32_t)chunkIndex) !=
       redundantViewportScissorChunks.end())
      return false;

    // Preserve state changes and synchronisation between selected draws. The action chunks of any
    // unselected physical actions have already been rejected by discardedActionChunks.
    if(chunkIndex > firstSelectedChunk && chunkIndex < lastSelectedChunk)
      return true;

    if(DiscardPreActionSynchronisationChunk(chunk->metadata.chunkID))
      return false;

    if(isOptimisedStateChunk(chunk->metadata.chunkID))
      return requiredStateChunks.find((uint32_t)chunkIndex) != requiredStateChunks.end();

    if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindPipeline)
    {
      const SDObject *pipeline = chunk->FindChild("pipeline");
      if(pipeline && targetPipelines.find(pipeline->AsResourceId()) == targetPipelines.end())
        return false;
    }

    if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBindDescriptorSets)
    {
      const SDObject *descriptorSets = chunk->FindChild("pDescriptorSets");
      bool contributesCurrentSet = false;
      if(descriptorSets)
      {
        for(ResourceId descriptorSet : targetDescriptorSets)
        {
          if(StructuredObjectReferencesResource(descriptorSets, descriptorSet))
          {
            contributesCurrentSet = true;
            break;
          }
        }
      }

      if(descriptorSets && !contributesCurrentSet)
        return false;
    }

    return true;
  };

  for(size_t i = captureBeginIndex + 1; i < source->chunks.size(); ++i)
  {
    if(!retainedFrameChunk(i))
      continue;

    if(snapshot.commandRange)
    {
      auto replacement = snapshot.replacementChunks.find((uint32_t)i);
      const SDChunk *retained = replacement == snapshot.replacementChunks.end()
                                    ? source->chunks[i]
                                    : snapshot.rangePatches.chunks[replacement->second];
      GatherStructuredResourceIds(retained, retainedResources);
    }
    else if(i == targetQueueSubmitChunk)
    {
      SDChunk *patchedSubmit = source->chunks[i]->Duplicate();
      if(PatchQueueSubmitForCommandBuffer(patchedSubmit, submittedCommandBufferReference))
        GatherStructuredResourceIds(patchedSubmit, retainedResources);
      delete patchedSubmit;
    }
    else if(requiredExecuteChunks.find(i) != requiredExecuteChunks.end())
    {
      SDChunk *patchedExecute = source->chunks[i]->Duplicate();
      if(PatchExecuteCommandsForCommandBuffer(patchedExecute, requiredExecuteChunks[i]))
        GatherStructuredResourceIds(patchedExecute, retainedResources);
      delete patchedExecute;
    }
    else
    {
      GatherStructuredResourceIds(source->chunks[i], retainedResources);
    }
  }

  // Original handles referenced by cloned pass/pipeline records must be retained too. Synthetic
  // handles have no source ResourceDescription and are emitted alongside their source creations.
  for(const SDChunk *patch : snapshot.rangePatches.chunks)
    GatherStructuredResourceIds(patch, retainedResources);

  std::set<uint32_t> allResourceInitialisationChunks;
  for(const ResourceDescription &description : m_Resources)
    for(uint32_t chunkIndex : description.initialisationChunks)
      allResourceInitialisationChunks.insert(chunkIndex);

  std::set<uint32_t> retainedResourceInitialisationChunks;
  rdcarray<ResourceId> pendingResources;
  for(ResourceId id : retainedResources)
    pendingResources.push_back(id);

  for(size_t pendingIndex = 0; pendingIndex < pendingResources.size(); ++pendingIndex)
  {
    const ResourceId id = pendingResources[pendingIndex];
    auto resourceIndex = m_ResourceIdx.find(id);
    if(resourceIndex == m_ResourceIdx.end())
      continue;

    const ResourceDescription &description = m_Resources[resourceIndex->second];
    for(ResourceId parent : description.parentResources)
    {
      if(parent != ResourceId() && retainedResources.insert(parent).second)
        pendingResources.push_back(parent);
    }

    for(uint32_t chunkIndex : description.initialisationChunks)
    {
      if(chunkIndex >= source->chunks.size())
        continue;

      retainedResourceInitialisationChunks.insert(chunkIndex);

      std::set<ResourceId> chunkResources;
      GatherStructuredResourceIds(source->chunks[chunkIndex], chunkResources);
      for(ResourceId dependency : chunkResources)
      {
        if(dependency != ResourceId() && retainedResources.insert(dependency).second)
          pendingResources.push_back(dependency);
      }
    }
  }

  const SDChunk *sourceRenderPassChunk = NULL;
  if(classicRenderPass)
  {
    for(const SDChunk *chunk : source->chunks)
    {
      if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkCreateRenderPass &&
         chunk->metadata.chunkID != (uint32_t)VulkanChunk::vkCreateRenderPass2)
        continue;

      const SDObject *renderPass = chunk->FindChild("RenderPass");
      if(renderPass && renderPass->AsResourceId() == snapshot.renderState.GetRenderPass())
      {
        sourceRenderPassChunk = chunk;
        break;
      }
    }

    if(sourceRenderPassChunk == NULL)
      return RDResult(ResultCode::DataNotAvailable,
                      "Could not locate the selected draw's render-pass creation chunk");
  }

  // The snapshot replaces the original frame's preceding writes. Its memory must therefore
  // be restored before the retained actions, even when the source frame classified that memory
  // as CompleteWrite. Keeping those classifications would clear valid snapshot bytes and wait
  // for writes which were removed by the crop. ReadBeforeWrite also restores the starting bytes
  // on every replay when a retained action writes a snapshotted buffer.
  std::set<ResourceId> snapshotMemoryIds;
  for(const ActionSnapshotMemory &memory : snapshot.memories)
    snapshotMemoryIds.insert(memory.id);

  rdcarray<MemRefInterval> exportedMemoryRefs;
  std::set<ResourceId> emittedSnapshotMemoryRefs;
  for(const SDChunk *chunk : source->chunks)
  {
    if(chunk->metadata.chunkID != (uint32_t)VulkanChunk::DeviceMemoryRefs)
      continue;

    const SDObject *data = chunk->FindChild("data");
    if(data == NULL)
      return RDResult(ResultCode::APIDataCorrupted, "Device memory references have no data array");

    for(size_t refIndex = 0; refIndex < data->NumChildren(); ++refIndex)
    {
      const SDObject *interval = data->GetChild(refIndex);
      const SDObject *memory = interval->FindChild("memory");
      const SDObject *start = interval->FindChild("start");
      const SDObject *refType = interval->FindChild("refType");
      if(memory == NULL || start == NULL || refType == NULL)
        return RDResult(ResultCode::APIDataCorrupted, "Device memory reference is incomplete");

      const ResourceId id = memory->AsResourceId();
      if(snapshotMemoryIds.find(id) != snapshotMemoryIds.end())
      {
        if(emittedSnapshotMemoryRefs.insert(id).second)
          exportedMemoryRefs.push_back({id, 0, eFrameRef_ReadBeforeWrite});
      }
      else
      {
        exportedMemoryRefs.push_back({id, start->AsUInt64(), (FrameRefType)refType->AsUInt64()});
      }
    }
  }
  for(ResourceId id : snapshotMemoryIds)
    if(emittedSnapshotMemoryRefs.insert(id).second)
      exportedMemoryRefs.push_back({id, 0, eFrameRef_ReadBeforeWrite});

  const rdcstr tempPath = path + ".action_crop.tmp";
  FileIO::CreateParentDirectory(tempPath);
  FileIO::Delete(tempPath);

  RDCFile *output = new RDCFile;
  output->SetData(RDCDriver::Vulkan, ToStr(RDCDriver::Vulkan), OSUtility::GetMachineIdent(), NULL, 0,
                  1.0);
  output->Create(tempPath);
  if(output->Error() != ResultCode::Succeeded)
  {
    RDResult createError = output->Error();
    delete output;
    FileIO::Delete(tempPath);
    return createError;
  }

  SectionProperties props;
  props.flags = SectionFlags::LZ4Compressed;
  props.version = source->version;
  props.type = SectionType::FrameCapture;
  props.name = ToStr(props.type);

  StreamWriter *captureWriter = output->WriteSection(props);
  if(captureWriter == NULL)
  {
    delete output;
    FileIO::Delete(tempPath);
    return RDResult(ResultCode::FileIOFailed, "Could not create the FrameCapture section");
  }

  RDResult result = ResultCode::Succeeded;
  bool createdSyntheticRenderPass = !classicRenderPass;
  bool createdSyntheticFramebuffer = !classicRenderPass;
  std::set<ResourceId> pendingGraphicsPipelines = targetPipelines;
  if(!classicRenderPass || snapshot.renderState.graphics.shaderObject)
    pendingGraphicsPipelines.clear();
  bool patchedClassicRenderPassBegin = !classicRenderPass;
  bool patchedDynamicRendering = !drawAction || classicRenderPass;
  std::set<uint32_t> emittedRangeInitialisation;

  {
    WriteSerialiser ser(captureWriter, Ownership::Nothing);
    ser.SetVersion(source->version);
    ser.SetUserData(m_pDriver->GetResourceManager());

    auto writeSourceSegment = [&](size_t begin, size_t end, bool filterFrame) {
      BorrowedStructuredFile segment;
      segment.version = source->version;
      for(bytebuf *buffer : source->buffers)
        segment.buffers.push_back(buffer);

      auto ensureSyntheticRenderPass = [&]() {
        if(createdSyntheticRenderPass)
          return true;

        size_t missingBuffer = 0;
        if(!HasStructuredBufferPayloads(sourceRenderPassChunk, *source, missingBuffer))
        {
          result = RDResult(ResultCode::DataNotAvailable,
                            "Structured buffers required by the synthetic render pass are missing");
          return false;
        }

        SDChunk *synthetic = sourceRenderPassChunk->Duplicate();
        synthetic->metadata.length = 0;
        SetStructuredResourceId(synthetic->FindChild("RenderPass"), syntheticRenderPass);
        if(!RetainRenderPassSubpassRange(synthetic, snapshot.firstSubpass, snapshot.lastSubpass))
        {
          delete synthetic;
          result = RDResult(ResultCode::APIDataCorrupted,
                            "Could not retain the selected render-pass subpass range");
          return false;
        }

        PatchAttachmentLoadOps(synthetic, true);
        segment.chunks.push_back(synthetic);
        createdSyntheticRenderPass = true;
        return true;
      };

      std::function<bool(uint32_t)> emitRangeInitialisation = [&](uint32_t index) {
        if(emittedRangeInitialisation.find(index) != emittedRangeInitialisation.end())
          return true;
        auto dependency = snapshot.initialisationDependencies.find(index);
        if(dependency != snapshot.initialisationDependencies.end() &&
           !emitRangeInitialisation(dependency->second))
          return false;
        const SDChunk *patch = snapshot.rangePatches.chunks[index];
        size_t missingBuffer = 0;
        if(!HasStructuredBufferPayloads(patch, *source, missingBuffer))
        {
          result = RDResult(ResultCode::DataNotAvailable,
                            "Structured buffers required by the range export are missing");
          return false;
        }
        segment.chunks.push_back(patch->Duplicate());
        emittedRangeInitialisation.insert(index);
        return true;
      };

      for(size_t i = begin; i < end; ++i)
      {
        const SDChunk *chunk = source->chunks[i];
        const SystemChunk system = (SystemChunk)chunk->metadata.chunkID;

        if(system == SystemChunk::InitialContents ||
           system == SystemChunk::InitialContentsList || system == SystemChunk::CaptureBegin ||
           system == SystemChunk::CaptureEnd)
          continue;

        // Emit the rebuilt table once alongside the new initial contents.
        if(chunk->metadata.chunkID == (uint32_t)VulkanChunk::DeviceMemoryRefs)
          continue;

        const bool resourceInitialisation =
            retainedResourceInitialisationChunks.find((uint32_t)i) !=
            retainedResourceInitialisationChunks.end();

        if(filterFrame && !resourceInitialisation && !retainedFrameChunk(i))
          continue;

        if(allResourceInitialisationChunks.find((uint32_t)i) !=
               allResourceInitialisationChunks.end() &&
           retainedResourceInitialisationChunks.find((uint32_t)i) ==
               retainedResourceInitialisationChunks.end())
          continue;

        size_t missingBuffer = 0;
        if(!HasStructuredBufferPayloads(chunk, *source, missingBuffer))
        {
          result = RDResult(
              ResultCode::DataNotAvailable,
              StringFormat::Fmt("Structured buffer %llu required by chunk %llu is unavailable; "
                                "reload the Vulkan capture before exporting the action",
                                (uint64_t)missingBuffer, (uint64_t)i));
          return false;
        }

        auto replacement = snapshot.replacementChunks.find((uint32_t)i);
        SDChunk *duplicate = replacement == snapshot.replacementChunks.end()
                                 ? chunk->Duplicate()
                                 : snapshot.rangePatches.chunks[replacement->second]->Duplicate();

        if(snapshot.commandRange)
        {
          // Generated definitions can depend on an RP whose original creation appeared later
          // than a compatible pipeline. Emit that RP first, as in the single-draw writer.
          segment.chunks.push_back(duplicate);
          auto extra = snapshot.extraInitialisation.find((uint32_t)i);
          if(extra != snapshot.extraInitialisation.end())
            for(uint32_t patch : extra->second)
              if(!emitRangeInitialisation(patch))
                return false;
          continue;
        }

        if(filterFrame && i == targetQueueSubmitChunk)
        {
          if(!PatchQueueSubmitForCommandBuffer(duplicate, submittedCommandBufferReference))
          {
            delete duplicate;
            result = RDResult(ResultCode::APIDataCorrupted,
                              "Could not patch the selected command buffer's queue submit");
            return false;
          }

          segment.chunks.push_back(duplicate);
          continue;
        }

        auto execute = requiredExecuteChunks.find(i);
        if(filterFrame && execute != requiredExecuteChunks.end())
        {
          if(!PatchExecuteCommandsForCommandBuffer(duplicate, execute->second))
          {
            delete duplicate;
            result = RDResult(ResultCode::APIDataCorrupted,
                              "Could not patch a parent command buffer's execute command");
            return false;
          }

          segment.chunks.push_back(duplicate);
          continue;
        }

        if(classicRenderPass &&
           chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkBeginCommandBuffer)
        {
          SDObject *commandBuffer = duplicate->FindChild("CommandBuffer");
          SDObject *beginInfo = duplicate->FindChild("BeginInfo");
          SDObject *inheritance = beginInfo ? beginInfo->FindChild("pInheritanceInfo") : NULL;
          if(commandBuffer && commandBuffer->AsResourceId() == targetCommandBuffer && inheritance)
          {
            SetStructuredResourceId(inheritance->FindChild("renderPass"), syntheticRenderPass);
            SetStructuredResourceId(inheritance->FindChild("framebuffer"), syntheticFramebuffer);
            SDObject *subpass = inheritance->FindChild("subpass");
            if(subpass)
              subpass->UInt64() = 0;
            duplicate->metadata.length = 0;
          }
        }

        if(classicRenderPass &&
           (chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCreateRenderPass ||
            chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCreateRenderPass2))
        {
          SDObject *renderPass = duplicate->FindChild("RenderPass");
          if(renderPass && renderPass->AsResourceId() == snapshot.renderState.GetRenderPass())
          {
            delete duplicate;

            if(!ensureSyntheticRenderPass())
              return false;
            continue;
          }
        }

        if(classicRenderPass &&
           chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCreateFramebuffer)
        {
          SDObject *framebuffer = duplicate->FindChild("Framebuffer");
          if(framebuffer && framebuffer->AsResourceId() == snapshot.renderState.GetFramebuffer())
          {
            delete duplicate;

            if(!ensureSyntheticRenderPass())
              return false;

            SDChunk *synthetic = chunk->Duplicate();
            synthetic->metadata.length = 0;
            SetStructuredResourceId(synthetic->FindChild("Framebuffer"), syntheticFramebuffer);
            SDObject *createInfo = synthetic->FindChild("CreateInfo");
            if(createInfo)
              SetStructuredResourceId(createInfo->FindChild("renderPass"), syntheticRenderPass);
            segment.chunks.push_back(synthetic);
            createdSyntheticFramebuffer = true;
            continue;
          }
        }

        if(classicRenderPass &&
           chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCreateGraphicsPipelines)
        {
          SDObject *pipeline = duplicate->FindChild("Pipeline");
          if(pipeline && targetPipelines.find(pipeline->AsResourceId()) != targetPipelines.end())
          {
            SDObject *createInfo = duplicate->FindChild("CreateInfo");
            if(createInfo)
            {
              // A pipeline can have been created against an older compatible render pass before
              // the captured framebuffer's render pass existed. Rewriting its handle requires
              // emitting the synthetic render pass first, rather than retaining source order.
              if(!ensureSyntheticRenderPass())
              {
                delete duplicate;
                return false;
              }
              SetStructuredResourceId(createInfo->FindChild("renderPass"), syntheticRenderPass);
              SDObject *subpass = createInfo->FindChild("subpass");
              if(subpass)
                subpass->UInt64() =
                    targetPipelineSubpasses[pipeline->AsResourceId()] - snapshot.firstSubpass;
              duplicate->metadata.length = 0;
              pendingGraphicsPipelines.erase(pipeline->AsResourceId());
            }
          }
        }

        if(classicRenderPass &&
           (chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBeginRenderPass ||
            chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBeginRenderPass2) &&
           requiredPassChunks.find((uint32_t)i) != requiredPassChunks.end())
        {
          SDObject *beginInfo = duplicate->FindChild("RenderPassBegin");
          if(beginInfo)
          {
            SetStructuredResourceId(beginInfo->FindChild("renderPass"), syntheticRenderPass);
            SetStructuredResourceId(beginInfo->FindChild("framebuffer"), syntheticFramebuffer);
            duplicate->metadata.length = 0;
            patchedClassicRenderPassBegin = true;
          }
        }

        if(drawAction && !classicRenderPass &&
           chunk->metadata.chunkID == (uint32_t)VulkanChunk::vkCmdBeginRendering &&
           requiredPassChunks.find((uint32_t)i) != requiredPassChunks.end())
        {
          PatchAttachmentLoadOps(duplicate, false);
          duplicate->metadata.length = 0;
          patchedDynamicRendering = true;
        }

        segment.chunks.push_back(duplicate);
      }

      ser.WriteStructuredFile(segment, NULL);
      return !ser.IsErrored();
    };

    if(!writeSourceSegment(0, initialListIndex, false) && result == ResultCode::Succeeded)
      result = ser.GetError();

    if(result == ResultCode::Succeeded)
    {
      for(const ActionSnapshotMemory &memory : snapshot.memories)
      {
        SCOPED_SERIALISE_CHUNK(SystemChunk::InitialContents,
                               memory.initialContents.size() + 128);
        if(!m_pDriver->Serialise_InitialStateFromBytes(ser, memory.id, eResDeviceMemory,
                                                       memory.initialContents))
          result = ser.GetError();
      }
    }

    if(result == ResultCode::Succeeded)
    {
      for(const ActionSnapshotDescriptors &descriptors : snapshot.descriptorSets)
      {
        SCOPED_SERIALISE_CHUNK(SystemChunk::InitialContents,
                               descriptors.slots.byteSize() + descriptors.inlineData.size() + 128);
        if(!m_pDriver->Serialise_DescriptorInitialState(
               ser, descriptors.id, descriptors.slots, descriptors.inlineData))
          result = ser.GetError();
      }
    }

    if(result == ResultCode::Succeeded)
    {
      for(const ActionSnapshotResource &resource : snapshot.resources)
      {
        if(resource.isBuffer)
          continue;

        SCOPED_SERIALISE_CHUNK(SystemChunk::InitialContents,
                               resource.initialContents.size() + 128);
        if(!m_pDriver->Serialise_InitialStateFromBytes(ser, resource.id, eResImage,
                                                       resource.initialContents))
          result = ser.GetError();
      }
    }

    if(result == ResultCode::Succeeded)
    {
      SCOPED_SERIALISE_CHUNK(VulkanChunk::DeviceMemoryRefs, exportedMemoryRefs.byteSize() + 128);
      if(!m_pDriver->GetResourceManager()->Serialise_DeviceMemoryRefs(ser, exportedMemoryRefs))
        result = ser.GetError();
    }

    if(result == ResultCode::Succeeded)
    {
      SCOPED_SERIALISE_CHUNK(SystemChunk::InitialContentsList,
                             initialIds.byteSize() + initialIds.size() * 8 + 32);
      if(!m_pDriver->Serialise_InitialContentsListFromIds(ser, initialIds))
        result = ser.GetError();
    }

    if(result == ResultCode::Succeeded &&
       !writeSourceSegment(initialListIndex + 1, captureBeginIndex, false))
      result = ser.GetError();

    if(result == ResultCode::Succeeded)
    {
      // CaptureBegin contains variable-sized ImageState data, so its exact size isn't known in
      // advance. The compressed section writer cannot seek to fix up a zero-length chunk header;
      // build this chunk in memory first and append its complete bytes to the section.
      WriteSerialiser captureBeginSer(
          new StreamWriter(StreamWriter::DefaultScratchSize), Ownership::Stream);
      captureBeginSer.SetVersion(source->version);
      captureBeginSer.SetUserData(m_pDriver->GetResourceManager());

      {
        ScopedChunk captureBeginScope(captureBeginSer, SystemChunk::CaptureBegin);
        if(!m_pDriver->Serialise_BeginCaptureFrameFromSnapshot(captureBeginSer, imageStates))
          result = captureBeginSer.GetError();
      }

      if(result == ResultCode::Succeeded)
      {
        captureWriter->Write(captureBeginSer.GetWriter()->GetData(),
                             captureBeginSer.GetWriter()->GetOffset());
        if(captureWriter->IsErrored())
          result = captureWriter->GetError();
      }
    }

    if(result == ResultCode::Succeeded &&
       !writeSourceSegment(captureBeginIndex + 1, source->chunks.size(), true) &&
       result == ResultCode::Succeeded)
      result = ser.GetError();

    if(result == ResultCode::Succeeded)
    {
      // Always terminate the cropped capture. Loading CaptureEnd adds an "End of Capture"
      // action when the final chunk is not a present. The source's presented image may have
      // been removed by the crop, so do not carry its image reference into the new capture.
      SCOPED_SERIALISE_CHUNK(SystemChunk::CaptureEnd, 64);
      SERIALISE_ELEMENT_LOCAL(PresentedImage, ResourceId()).TypedAs("VkImage"_lit);
      if(ser.IsErrored())
        result = ser.GetError();
    }

    if(result == ResultCode::Succeeded &&
       (!createdSyntheticRenderPass || !createdSyntheticFramebuffer ||
        !pendingGraphicsPipelines.empty() || !patchedClassicRenderPassBegin ||
        !patchedDynamicRendering))
      result = RDResult(ResultCode::DataNotAvailable,
                        "Could not construct the selected draw range's render pass");
  }

  captureWriter->Finish();
  if(result == ResultCode::Succeeded)
    result = captureWriter->GetError();
  delete captureWriter;

  delete output;

  bool movedOutput = false;
  if(result == ResultCode::Succeeded)
  {
    movedOutput = FileIO::Move(tempPath, path, true);
    if(!movedOutput)
      result = RDResult(ResultCode::FileIOFailed,
                        StringFormat::Fmt("Could not move cropped capture to %s", path.c_str()));
  }

  if(result != ResultCode::Succeeded)
    FileIO::Delete(tempPath);

  if(result == ResultCode::Succeeded)
  {
    RDCFile verification;
    verification.Open(path);
    if(verification.Error() != ResultCode::Succeeded)
      result = verification.Error();
    else if(verification.SectionIndex(SectionType::FrameCapture) < 0)
      result = RDResult(ResultCode::APIDataCorrupted,
                        "The cropped RDC has no FrameCapture section");
  }

  if(result != ResultCode::Succeeded && movedOutput)
    FileIO::Delete(path);

  return result;
}

rdcarray<uint32_t> VulkanReplay::GetPassEvents(uint32_t eventId)
{
  rdcarray<uint32_t> passEvents;

  const ActionDescription *action = m_pDriver->GetAction(eventId);

  if(!action)
    return passEvents;

  // for vulkan a pass == a renderpass, if we're not inside a
  // renderpass then there are no pass events.
  const ActionDescription *start = action;
  while(start)
  {
    // if we've come to the beginning of a pass, break out of the loop, we've
    // found the start.
    // Note that vkCmdNextSubPass has both Begin and End flags set, so it will
    // break out here before we hit the terminating case looking for ActionFlags::EndPass
    if(start->flags & ActionFlags::BeginPass)
      break;

    // if we come to the END of a pass, since we were iterating backwards that
    // means we started outside of a pass, so return empty set.
    // Note that vkCmdNextSubPass has both Begin and End flags set, so it will
    // break out above before we hit this terminating case
    if(start->flags & ActionFlags::EndPass)
      return passEvents;

    // if we've come to the start of the log we were outside of a render pass
    // to start with
    if(start->previous == NULL)
      return passEvents;

    // step back
    start = start->previous;
  }

  // store all the action eventIDs up to the one specified at the start
  while(start)
  {
    if(start->eventId >= action->eventId)
      break;

    // include pass boundaries, these will be filtered out later
    // so we don't actually do anything (init postvs/action overlay)
    // but it's useful to have the first part of the pass as part
    // of the list
    if(start->flags & (ActionFlags::MeshDispatch | ActionFlags::Drawcall | ActionFlags::PassBoundary))
      passEvents.push_back(start->eventId);

    start = start->next;
  }

  return passEvents;
}

rdcarray<DebugMessage> VulkanReplay::GetDebugMessages()
{
  return m_pDriver->GetDebugMessages();
}

ResourceDescription &VulkanReplay::GetResourceDesc(ResourceId id)
{
  auto it = m_ResourceIdx.find(id);
  if(it == m_ResourceIdx.end())
  {
    m_ResourceIdx[id] = m_Resources.size();
    m_Resources.push_back(ResourceDescription());
    m_Resources.back().resourceId = id;
    return m_Resources.back();
  }

  return m_Resources[it->second];
}

rdcarray<ResourceDescription> VulkanReplay::GetResources()
{
  return m_Resources;
}

rdcarray<DescriptorStoreDescription> VulkanReplay::GetDescriptorStores()
{
  return m_DescriptorStores;
}

void VulkanReplay::RegisterDescriptorStore(const DescriptorStoreDescription &desc)
{
  m_DescriptorStores.push_back(desc);
}

rdcarray<TextureDescription> VulkanReplay::GetTextures()
{
  rdcarray<TextureDescription> texs;

  for(auto it = m_pDriver->m_ImageStates.begin(); it != m_pDriver->m_ImageStates.end(); ++it)
  {
    // skip textures that aren't from the capture
    if(ResourceIDGen::IsReplayOnlyID(it->first))
      continue;

    texs.push_back(GetTexture(it->first));
  }

  return texs;
}

rdcarray<BufferDescription> VulkanReplay::GetBuffers()
{
  rdcarray<BufferDescription> bufs;

  for(auto it = m_pDriver->m_CreationInfo.m_Buffer.begin();
      it != m_pDriver->m_CreationInfo.m_Buffer.end(); ++it)
  {
    // skip buffers that aren't from the capture
    if(ResourceIDGen::IsReplayOnlyID(it->first))
      continue;

    bufs.push_back(GetBuffer(it->first));
  }

  // sort the buffers by ID
  std::sort(bufs.begin(), bufs.end());

  return bufs;
}

TextureDescription VulkanReplay::GetTexture(ResourceId id)
{
  VulkanCreationInfo::Image &iminfo = m_pDriver->m_CreationInfo.m_Image[id];

  TextureDescription ret = {};
  ret.resourceId = id;
  ret.arraysize = iminfo.arrayLayers;
  ret.creationFlags = iminfo.creationFlags;
  ret.cubemap = iminfo.cube;
  ret.width = iminfo.extent.width;
  ret.height = iminfo.extent.height;
  ret.depth = iminfo.extent.depth;
  ret.mips = iminfo.mipLevels;

  ret.byteSize = 0;
  for(uint32_t s = 0; s < ret.mips; s++)
    ret.byteSize += GetByteSize(ret.width, ret.height, ret.depth, iminfo.format, s);
  ret.byteSize *= ret.arraysize;

  ret.msQual = 0;
  ret.msSamp = RDCMAX(1U, (uint32_t)iminfo.samples);

  ret.byteSize *= ret.msSamp;

  ret.format = MakeResourceFormat(iminfo.format);

  switch(iminfo.type)
  {
    case VK_IMAGE_TYPE_1D:
      ret.type = iminfo.arrayLayers > 1 ? TextureType::Texture1DArray : TextureType::Texture1D;
      ret.dimension = 1;
      break;
    case VK_IMAGE_TYPE_2D:
      if(ret.msSamp > 1)
        ret.type = iminfo.arrayLayers > 1 ? TextureType::Texture2DMSArray : TextureType::Texture2DMS;
      else if(ret.cubemap)
        ret.type = iminfo.arrayLayers > 6 ? TextureType::TextureCubeArray : TextureType::TextureCube;
      else
        ret.type = iminfo.arrayLayers > 1 ? TextureType::Texture2DArray : TextureType::Texture2D;
      ret.dimension = 2;
      break;
    case VK_IMAGE_TYPE_3D:
      ret.type = TextureType::Texture3D;
      ret.dimension = 3;
      break;
    default:
      ret.dimension = 2;
      RDCERR("Unexpected image type");
      break;
  }

  return ret;
}

BufferDescription VulkanReplay::GetBuffer(ResourceId id)
{
  VulkanCreationInfo::Buffer &bufinfo = m_pDriver->m_CreationInfo.m_Buffer[id];

  BufferDescription ret;
  ret.resourceId = id;
  ret.length = bufinfo.size;
  ret.creationFlags = BufferCategory::NoFlags;
  ret.gpuAddress = bufinfo.gpuAddress;

  if(bufinfo.usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT))
    ret.creationFlags |= BufferCategory::ReadWrite;
  if(bufinfo.usage & (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT))
    ret.creationFlags |= BufferCategory::Constants;
  if(bufinfo.usage & (VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT))
    ret.creationFlags |= BufferCategory::Indirect;
  if(bufinfo.usage & (VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
    ret.creationFlags |= BufferCategory::Index;
  if(bufinfo.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
    ret.creationFlags |= BufferCategory::Vertex;

  return ret;
}

rdcarray<ShaderEntryPoint> VulkanReplay::GetShaderEntryPoints(ResourceId shader)
{
  auto shad = m_pDriver->m_CreationInfo.m_ShaderModule.find(shader);

  if(shad == m_pDriver->m_CreationInfo.m_ShaderModule.end())
    return {};

  return shad->second.spirv.EntryPoints();
}

const ShaderReflection *VulkanReplay::GetShader(ResourceId pipeline, ResourceId shader,
                                                ShaderEntryPoint entry)
{
  auto shad = m_pDriver->m_CreationInfo.m_ShaderModule.find(shader);

  if(shad == m_pDriver->m_CreationInfo.m_ShaderModule.end())
  {
    RDCERR("Can't get shader details");
    return NULL;
  }

  // if this shader was never used in a pipeline the reflection won't be prepared. Do that now -
  // this will be ignored if it was already prepared.
  shad->second.GetReflection(entry.stage, entry.name, pipeline)
      .Init(GetResourceManager(), m_pDriver->m_CreationInfo, shader, shad->second.spirv, entry.name,
            VkShaderStageFlagBits(1 << uint32_t(entry.stage)), {});

  return shad->second.GetReflection(entry.stage, entry.name, pipeline).refl;
}

rdcarray<rdcstr> VulkanReplay::GetDisassemblyTargets(bool withPipeline)
{
  rdcarray<rdcstr> ret;

  if(withPipeline && m_pDriver->GetExtensions(NULL).ext_AMD_shader_info)
    ret.push_back(AMDShaderInfoTarget);

  if(withPipeline && m_pDriver->GetExtensions(NULL).ext_KHR_pipeline_executable_properties)
    ret.push_back(KHRExecutablePropertiesTarget);

  // default is always first
  ret.insert(0, SPIRVDisassemblyTarget);

  // could add canonical disassembly here if spirv-dis is available
  // Ditto for SPIRV-cross (to glsl/hlsl)

  return ret;
}

void VulkanReplay::CachePipelineExecutables(ResourceId pipeline)
{
  auto it = m_PipelineExecutables.insert({pipeline, rdcarray<PipelineExecutables>()});

  if(!it.second)
    return;

  rdcarray<PipelineExecutables> &data = it.first->second;

  VkPipeline pipe = m_pDriver->GetResourceManager()->GetHandle<VkPipeline>(pipeline);

  VkPipelineInfoKHR pipeInfo = {
      VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
      NULL,
      Unwrap(pipe),
  };

  VkDevice dev = m_pDriver->GetDev();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  uint32_t execCount = 0;
  vt->GetPipelineExecutablePropertiesKHR(Unwrap(dev), &pipeInfo, &execCount, NULL);

  rdcarray<VkPipelineExecutablePropertiesKHR> executables;
  executables.resize(execCount);
  for(uint32_t i = 0; i < execCount; i++)
    executables[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
  data.resize(execCount);
  vt->GetPipelineExecutablePropertiesKHR(Unwrap(dev), &pipeInfo, &execCount, executables.data());

  for(uint32_t i = 0; i < execCount; i++)
  {
    const VkPipelineExecutablePropertiesKHR &exec = executables[i];
    PipelineExecutables &out = data[i];
    out.name = exec.name;
    out.description = exec.description;
    out.stages = exec.stages;
    out.subgroupSize = exec.subgroupSize;
    rdcarray<VkPipelineExecutableStatisticKHR> &stats = out.statistics;
    rdcarray<VkPipelineExecutableInternalRepresentationKHR> &irs = out.representations;

    VkPipelineExecutableInfoKHR pipeExecInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
        NULL,
        Unwrap(pipe),
        i,
    };

    // enumerate statistics
    uint32_t statCount = 0;
    vt->GetPipelineExecutableStatisticsKHR(Unwrap(dev), &pipeExecInfo, &statCount, NULL);

    stats.resize(statCount);
    for(uint32_t s = 0; s < statCount; s++)
      stats[s].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    vt->GetPipelineExecutableStatisticsKHR(Unwrap(dev), &pipeExecInfo, &statCount, stats.data());

    // enumerate internal representations
    uint32_t irCount = 0;
    vt->GetPipelineExecutableInternalRepresentationsKHR(Unwrap(dev), &pipeExecInfo, &irCount, NULL);

    irs.resize(irCount);
    for(uint32_t ir = 0; ir < irCount; ir++)
      irs[ir].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
    vt->GetPipelineExecutableInternalRepresentationsKHR(Unwrap(dev), &pipeExecInfo, &irCount,
                                                        irs.data());

    // need to now allocate space, and try again
    out.irbytes.resize(irCount);
    for(uint32_t ir = 0; ir < irCount; ir++)
    {
      out.irbytes[ir].resize(irs[ir].dataSize);
      irs[ir].pData = out.irbytes[ir].data();
    }

    vt->GetPipelineExecutableInternalRepresentationsKHR(Unwrap(dev), &pipeExecInfo, &irCount,
                                                        irs.data());
  }
}

rdcstr VulkanReplay::DisassembleShader(ResourceId pipeline, const ShaderReflection *refl,
                                       const rdcstr &target)
{
  auto it = m_pDriver->m_CreationInfo.m_ShaderModule.find(refl->resourceId);

  if(it == m_pDriver->m_CreationInfo.m_ShaderModule.end())
    return "; Invalid Shader Specified";

  if(target == SPIRVDisassemblyTarget || target.empty())
  {
    VulkanCreationInfo::ShaderModuleReflection &moduleRefl =
        it->second.GetReflection(refl->stage, refl->entryPoint, pipeline);
    moduleRefl.PopulateDisassembly(it->second.spirv);

    return moduleRefl.disassembly;
  }

  VkDevice dev = m_pDriver->GetDev();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  if(target == AMDShaderInfoTarget && vt->GetShaderInfoAMD)
  {
    if(pipeline == ResourceId())
    {
      return "; No pipeline specified, VK_AMD_shader_info disassembly is not available\n"
             "; Shader must be disassembled with a specific pipeline.";
    }

    VkPipeline pipe = m_pDriver->GetResourceManager()->GetHandle<VkPipeline>(pipeline);

    VkShaderStageFlagBits stageBit = VkShaderStageFlagBits(
        1 << it->second.GetReflection(refl->stage, refl->entryPoint, pipeline).stageIndex);

    size_t size;
    vt->GetShaderInfoAMD(Unwrap(dev), Unwrap(pipe), stageBit, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,
                         &size, NULL);

    rdcstr disasm;
    disasm.resize(size);
    vt->GetShaderInfoAMD(Unwrap(dev), Unwrap(pipe), stageBit, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,
                         &size, (void *)disasm.data());

    return disasm;
  }

  if(target == KHRExecutablePropertiesTarget && vt->GetPipelineExecutablePropertiesKHR)
  {
    if(pipeline == ResourceId())
    {
      return "; No pipeline specified, VK_KHR_pipeline_executable_properties disassembly is not "
             "available\n"
             "; Shader must be disassembled with a specific pipeline.";
    }

    CachePipelineExecutables(pipeline);

    VkShaderStageFlagBits stageBit = VkShaderStageFlagBits(
        1 << it->second.GetReflection(refl->stage, refl->entryPoint, pipeline).stageIndex);

    const rdcarray<PipelineExecutables> &executables = m_PipelineExecutables[pipeline];

    rdcstr disasm;

    for(const PipelineExecutables &exec : executables)
    {
      // if this executable is associated with our stage, definitely include it. If this executable
      // is associated with *no* stages, then also include it (since we don't know what it
      // corresponds to)
      if((exec.stages & stageBit) || exec.stages == 0)
      {
        disasm += "======== " + exec.name + " ========\n\n";
        disasm += exec.description + "\n\n";

        // statistics first
        disasm += StringFormat::Fmt(
            "==== Statistics ====\n\n"
            "Subgroup Size: %u"
            "      // the subgroup size with which this executable is dispatched.\n",
            exec.subgroupSize);

        for(const VkPipelineExecutableStatisticKHR &stat : exec.statistics)
        {
          rdcstr value;

          switch(stat.format)
          {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
              value = stat.value.b32 ? "true" : "false";
              break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
              value = ToStr(stat.value.i64);
              break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
              value = ToStr(stat.value.u64);
              break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
              value = ToStr(stat.value.f64);
              break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_MAX_ENUM_KHR: value = "???"; break;
          }

          disasm +=
              StringFormat::Fmt("%s: %s      // %s\n", stat.name, value.c_str(), stat.description);
        }

        // then IRs

        if(!exec.representations.empty())
          disasm += "\n\n==== Internal Representations ====\n\n";

        for(const VkPipelineExecutableInternalRepresentationKHR &ir : exec.representations)
        {
          disasm += "---- " + rdcstr(ir.name) + " ----\n\n";
          disasm += "; " + rdcstr(ir.description) + "\n\n";
          if(ir.isText)
          {
            char *str = (char *)ir.pData;
            // should already be NULL terminated but let's be sure
            str[ir.dataSize - 1] = 0;
            disasm += str;
          }
          else
          {
            // canonical hexdump display
            size_t bytesRemaining = ir.dataSize;
            size_t offset = 0;
            const byte *src = (const byte *)ir.pData;
            while(bytesRemaining > 0)
            {
              uint8_t row[16];
              const size_t copySize = RDCMIN(sizeof(row), bytesRemaining);

              memcpy(row, src + offset, copySize);

              disasm += StringFormat::Fmt("%08zx ", offset);
              for(size_t b = 0; b < 16; b++)
              {
                if(b < bytesRemaining)
                  disasm += StringFormat::Fmt("%02hhx ", row[b]);
                else
                  disasm += "   ";

                if(b == 7 || b == 15)
                  disasm += " ";
              }

              disasm += "|";

              for(size_t b = 0; b < 16; b++)
              {
                if(b < bytesRemaining)
                {
                  char c = (char)row[b];
                  if(isprint(c))
                    disasm.push_back(c);
                  else
                    disasm.push_back('.');
                }
              }

              disasm += "|";

              disasm += "\n";

              offset += copySize;
              bytesRemaining -= copySize;
            }

            disasm += StringFormat::Fmt("%08zx", offset);
          }
        }
      }
    }

    return disasm;
  }

  return StringFormat::Fmt("; Invalid disassembly target %s", target.c_str());
}

void VulkanReplay::RenderCheckerboard(FloatVector dark, FloatVector light)
{
  auto it = m_OutputWindows.find(m_ActiveWinID);
  if(m_ActiveWinID == 0 || it == m_OutputWindows.end())
    return;

  OutputWindow &outw = it->second;

  // if the swapchain failed to create, do nothing. We will try to recreate it
  // again in CheckResizeOutputWindow (once per render 'frame')
  if(outw.m_WindowSystem != WindowingSystem::Headless && outw.swap == VK_NULL_HANDLE)
    return;

  VkDevice dev = m_pDriver->GetDev();
  VkCommandBuffer cmd = m_pDriver->GetNextCmd();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  if(cmd == VK_NULL_HANDLE)
    return;

  VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

  VkResult vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
  CHECK_VKR(m_pDriver, vkr);

  uint32_t uboOffs = 0;

  VkRenderPassBeginInfo rpbegin = {
      VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      NULL,
      Unwrap(outw.rp),
      Unwrap(outw.fb),
      {{
           0,
           0,
       },
       {m_DebugWidth, m_DebugHeight}},
      0,
      NULL,
  };
  vt->CmdBeginRenderPass(Unwrap(cmd), &rpbegin, VK_SUBPASS_CONTENTS_INLINE);

  if(m_Overlay.m_CheckerPipeline != VK_NULL_HANDLE)
  {
    CheckerboardUBOData *data = (CheckerboardUBOData *)m_Overlay.m_CheckerUBO.Map(&uboOffs);
    if(!data)
      return;
    data->BorderWidth = 0.0f;
    data->RectPosition = Vec2f();
    data->RectSize = Vec2f();
    data->CheckerSquareDimension = 64.0f;
    data->InnerColor = Vec4f();

    data->PrimaryColor = ConvertSRGBToLinear(light);
    data->SecondaryColor = ConvertSRGBToLinear(dark);
    m_Overlay.m_CheckerUBO.Unmap();

    vt->CmdBindPipeline(Unwrap(cmd), VK_PIPELINE_BIND_POINT_GRAPHICS,
                        outw.dsimg == VK_NULL_HANDLE ? Unwrap(m_Overlay.m_CheckerPipeline)
                                                     : Unwrap(m_Overlay.m_CheckerMSAAPipeline));
    vt->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_GRAPHICS,
                              Unwrap(m_Overlay.m_CheckerPipeLayout), 0, 1,
                              UnwrapPtr(m_Overlay.m_CheckerDescSet), 1, &uboOffs);

    VkViewport viewport = {0.0f, 0.0f, (float)m_DebugWidth, (float)m_DebugHeight, 0.0f, 1.0f};
    vt->CmdSetViewport(Unwrap(cmd), 0, 1, &viewport);

    vt->CmdDraw(Unwrap(cmd), 4, 1, 0, 0);

    if(m_pDriver->GetDriverInfo().QualcommLeakingUBOOffsets())
    {
      uboOffs = 0;
      vt->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                Unwrap(m_Overlay.m_CheckerPipeLayout), 0, 1,
                                UnwrapPtr(m_Overlay.m_CheckerDescSet), 1, &uboOffs);
    }
  }
  else
  {
    // some mobile chips fail to create the checkerboard pipeline. Use an alternate approach with
    // CmdClearAttachment and many rects.

    VkClearAttachment lightCol = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{light.x, light.y, light.z, light.w}}}};
    VkClearAttachment darkCol = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{dark.x, dark.y, dark.z, dark.w}}}};

    VkClearRect fullRect = {{
                                {0, 0},
                                {outw.width, outw.height},
                            },
                            0,
                            1};

    vt->CmdClearAttachments(Unwrap(cmd), 1, &lightCol, 1, &fullRect);

    rdcarray<VkClearRect> squares;

    for(int32_t y = 0; y < (int32_t)outw.height; y += 128)
    {
      for(int32_t x = 0; x < (int32_t)outw.width; x += 128)
      {
        VkClearRect square = {{
                                  {x, y},
                                  {64, 64},
                              },
                              0,
                              1};

        squares.push_back(square);

        square.rect.offset.x += 64;
        square.rect.offset.y += 64;
        squares.push_back(square);
      }
    }

    vt->CmdClearAttachments(Unwrap(cmd), 1, &darkCol, (uint32_t)squares.size(), squares.data());
  }

  vt->CmdEndRenderPass(Unwrap(cmd));

  vkr = vt->EndCommandBuffer(Unwrap(cmd));
  CHECK_VKR(m_pDriver, vkr);

  if(Vulkan_Debug_SingleSubmitFlushing())
    m_pDriver->SubmitCmds();
}

void VulkanReplay::RenderHighlightBox(float w, float h, float scale)
{
  auto it = m_OutputWindows.find(m_ActiveWinID);
  if(m_ActiveWinID == 0 || it == m_OutputWindows.end())
    return;

  OutputWindow &outw = it->second;

  // if the swapchain failed to create, do nothing. We will try to recreate it
  // again in CheckResizeOutputWindow (once per render 'frame')
  if(outw.m_WindowSystem != WindowingSystem::Headless && outw.swap == VK_NULL_HANDLE)
    return;

  VkDevice dev = m_pDriver->GetDev();
  VkCommandBuffer cmd = m_pDriver->GetNextCmd();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  if(cmd == VK_NULL_HANDLE)
    return;

  VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

  VkResult vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
  CHECK_VKR(m_pDriver, vkr);

  {
    VkRenderPassBeginInfo rpbegin = {
        VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        NULL,
        Unwrap(outw.rp),
        Unwrap(outw.fb),
        {{
             0,
             0,
         },
         {m_DebugWidth, m_DebugHeight}},
        0,
        NULL,
    };
    vt->CmdBeginRenderPass(Unwrap(cmd), &rpbegin, VK_SUBPASS_CONTENTS_INLINE);

    VkClearAttachment black = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{0.0f, 0.0f, 0.0f, 1.0f}}}};
    VkClearAttachment white = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{1.0f, 1.0f, 1.0f, 1.0f}}}};

    uint32_t sz = uint32_t(scale);

    VkOffset2D tl = {int32_t(w / 2.0f + 0.5f), int32_t(h / 2.0f + 0.5f)};

    VkClearRect rect[4] = {
        {{
             {tl.x, tl.y},
             {1, sz},
         },
         0,
         1},
        {{
             {tl.x + (int32_t)sz, tl.y},
             {1, sz + 1},
         },
         0,
         1},
        {{
             {tl.x, tl.y},
             {sz, 1},
         },
         0,
         1},
        {{
             {tl.x, tl.y + (int32_t)sz},
             {sz, 1},
         },
         0,
         1},
    };

    // inner
    vt->CmdClearAttachments(Unwrap(cmd), 1, &white, 4, rect);

    rect[0].rect.offset.x--;
    rect[1].rect.offset.x++;
    rect[2].rect.offset.x--;
    rect[3].rect.offset.x--;

    rect[0].rect.offset.y--;
    rect[1].rect.offset.y--;
    rect[2].rect.offset.y--;
    rect[3].rect.offset.y++;

    rect[0].rect.extent.height += 2;
    rect[1].rect.extent.height += 2;
    rect[2].rect.extent.width += 2;
    rect[3].rect.extent.width += 2;

    // outer
    vt->CmdClearAttachments(Unwrap(cmd), 1, &black, 4, rect);

    vt->CmdEndRenderPass(Unwrap(cmd));
  }

  vkr = vt->EndCommandBuffer(Unwrap(cmd));
  CHECK_VKR(m_pDriver, vkr);

  if(Vulkan_Debug_SingleSubmitFlushing())
    m_pDriver->SubmitCmds();
}

void VulkanReplay::GetBufferData(ResourceId buff, uint64_t offset, uint64_t len, bytebuf &ret)
{
  bytebuf inlineData;
  bool useInlineData = false;

  // specialisation constants 'descriptor' stored in a pipeline or shader object
  auto pipe = m_pDriver->m_CreationInfo.m_Pipeline.find(buff);
  auto shad = m_pDriver->m_CreationInfo.m_ShaderObject.find(buff);
  if(pipe != m_pDriver->m_CreationInfo.m_Pipeline.end())
  {
    const VulkanCreationInfo::Pipeline &p = pipe->second;

    for(size_t i = 0; i < NumShaderStages; i++)
    {
      // set up the defaults
      if(p.shaders[i].refl)
      {
        for(size_t cb = 0; cb < p.shaders[i].refl->constantBlocks.size(); cb++)
        {
          if(p.shaders[i].refl->constantBlocks[cb].compileConstants)
          {
            for(const ShaderConstant &sc : p.shaders[i].refl->constantBlocks[cb].variables)
            {
              inlineData.resize_for_index(sc.byteOffset + sizeof(uint64_t));
              memcpy(inlineData.data() + sc.byteOffset, &sc.defaultValue, sizeof(uint64_t));
            }
            break;
          }
        }
      }

      // apply any specializations
      for(const SpecConstant &s : p.shaders[i].specialization)
      {
        int32_t idx = p.shaders[i].patchData->specIDs.indexOf(s.specID);

        if(idx == -1)
        {
          RDCWARN("Couldn't find offset for spec ID %u", s.specID);
          continue;
        }

        size_t offs = idx * sizeof(uint64_t);

        inlineData.resize_for_index(offs + sizeof(uint64_t));
        memcpy(inlineData.data() + offs, &s.value, s.dataSize);
      }
    }

    useInlineData = true;
  }
  else if(shad != m_pDriver->m_CreationInfo.m_ShaderObject.end())
  {
    const VulkanCreationInfo::ShaderEntry &shader = shad->second.shad;

    // set up the defaults
    if(shader.refl)
    {
      for(size_t cb = 0; cb < shader.refl->constantBlocks.size(); cb++)
      {
        if(shader.refl->constantBlocks[cb].compileConstants)
        {
          for(const ShaderConstant &sc : shader.refl->constantBlocks[cb].variables)
          {
            inlineData.resize_for_index(sc.byteOffset + sizeof(uint64_t));
            memcpy(inlineData.data() + sc.byteOffset, &sc.defaultValue, sizeof(uint64_t));
          }
          break;
        }
      }
    }

    // apply any specializations
    for(const SpecConstant &s : shader.specialization)
    {
      int32_t idx = shader.patchData->specIDs.indexOf(s.specID);

      if(idx == -1)
      {
        RDCWARN("Couldn't find offset for spec ID %u", s.specID);
        continue;
      }

      size_t offs = idx * sizeof(uint64_t);

      inlineData.resize_for_index(offs + sizeof(uint64_t));
      memcpy(inlineData.data() + offs, &s.value, s.dataSize);
    }

    useInlineData = true;
  }

  // push constants 'descriptor' stored in a command buffer
  if(m_pDriver->m_BakedCmdBufferInfo.find(buff) != m_pDriver->m_BakedCmdBufferInfo.end())
  {
    inlineData.assign(m_pDriver->m_RenderState.pushconsts, m_pDriver->m_RenderState.pushConstSize);
    useInlineData = true;
  }

  // inline uniform data inside a descriptor set
  auto descit = m_pDriver->m_DescriptorSetState.find(buff);
  if(descit != m_pDriver->m_DescriptorSetState.end())
  {
    const WrappedVulkan::DescriptorSetInfo &set = descit->second;

    inlineData = set.data.inlineBytes;
    useInlineData = true;
  }

  if(useInlineData)
  {
    if(offset >= inlineData.size())
      return;

    if(len == 0 || len > inlineData.size())
      len = inlineData.size() - offset;

    if(offset + len > inlineData.size())
    {
      RDCWARN(
          "Attempting to read off the end of current push constants (%llu %llu). Will be clamped "
          "(%llu)",
          offset, len, inlineData.size());
      len = RDCMIN(len, inlineData.size() - offset);
    }

    ret.resize((size_t)len);

    memcpy(ret.data(), inlineData.data() + offset, ret.size());

    return;
  }

  GetDebugManager()->GetBufferData(buff, offset, len, ret);
}

void VulkanReplay::FileChanged()
{
}

void VulkanReplay::GetInitialDriverVersion()
{
  RDCEraseEl(m_DriverInfo);

  VkInstance inst = m_pDriver->GetInstance();

  uint32_t count;
  VkResult vkr = ObjDisp(inst)->EnumeratePhysicalDevices(Unwrap(inst), &count, NULL);

  if(vkr != VK_SUCCESS)
  {
    RDCERR("Couldn't enumerate physical devices");
    return;
  }

  if(count == 0)
  {
    RDCERR("No physical devices available");
  }

  count = 1;
  VkPhysicalDevice firstDevice = VK_NULL_HANDLE;

  vkr = ObjDisp(inst)->EnumeratePhysicalDevices(Unwrap(inst), &count, &firstDevice);

  // incomplete is expected if multiple GPUs are present, and we're just grabbing the first
  if(vkr != VK_SUCCESS && vkr != VK_INCOMPLETE)
  {
    RDCERR("Couldn't fetch first physical device");
    return;
  }

  VkPhysicalDeviceProperties props = {};
  ObjDisp(inst)->GetPhysicalDeviceProperties(firstDevice, &props);

  VkPhysicalDeviceDriverProperties driverProps = {};
  GetPhysicalDeviceDriverProperties(ObjDisp(inst), firstDevice, driverProps);

  SetDriverInformation(props, driverProps);
}

void VulkanReplay::SetDriverInformation(const VkPhysicalDeviceProperties &props,
                                        const VkPhysicalDeviceDriverProperties &driverProps)
{
  VkDriverInfo info(props, driverProps);
  m_DriverInfo.vendor = info.Vendor();
  rdcstr versionString =
      StringFormat::Fmt("%s %u.%u.%u", props.deviceName, info.Major(), info.Minor(), info.Patch());
  versionString.resize(RDCMIN(versionString.size(), ARRAY_COUNT(m_DriverInfo.version) - 1));
  memcpy(m_DriverInfo.version, versionString.c_str(), versionString.size());
}

static TextureSwizzle Convert(VkComponentSwizzle src, int i)
{
  switch(src)
  {
    default: RDCWARN("Unexpected component swizzle value %d", (int)src); DELIBERATE_FALLTHROUGH();
    case VK_COMPONENT_SWIZZLE_IDENTITY: break;
    case VK_COMPONENT_SWIZZLE_ZERO: return TextureSwizzle::Zero;
    case VK_COMPONENT_SWIZZLE_ONE: return TextureSwizzle::One;
    case VK_COMPONENT_SWIZZLE_R: return TextureSwizzle::Red;
    case VK_COMPONENT_SWIZZLE_G: return TextureSwizzle::Green;
    case VK_COMPONENT_SWIZZLE_B: return TextureSwizzle::Blue;
    case VK_COMPONENT_SWIZZLE_A: return TextureSwizzle::Alpha;
  }

  return TextureSwizzle(uint32_t(TextureSwizzle::Red) + i);
}

static void Convert(TextureSwizzle4 &dst, VkComponentMapping src)
{
  dst.red = Convert(src.r, 0);
  dst.green = Convert(src.g, 1);
  dst.blue = Convert(src.b, 2);
  dst.alpha = Convert(src.a, 3);
}

void VulkanReplay::SavePipelineState(uint32_t eventId)
{
  if(!m_VulkanPipelineState)
    return;

  const VulkanRenderState &state = m_pDriver->m_RenderState;
  VulkanCreationInfo &c = m_pDriver->m_CreationInfo;

  VKPipe::State &ret = *m_VulkanPipelineState;

  VulkanResourceManager *rm = m_pDriver->GetResourceManager();

  VkMarkerRegion::Begin(StringFormat::Fmt("FetchShaderFeedback for %u", eventId));

  FetchShaderFeedback(eventId);

  VkMarkerRegion::End();

  {
    // reset the pipeline state, but keep the descriptor set arrays. This prevents needless
    // reallocations, we'll ensure that descriptors are fully overwritten below.
    rdcarray<VKPipe::DescriptorSet> graphicsDescriptors;
    rdcarray<VKPipe::DescriptorSet> computeDescriptors;

    ret.graphics.descriptorSets.swap(graphicsDescriptors);
    ret.compute.descriptorSets.swap(computeDescriptors);

    ret = VKPipe::State();

    ret.graphics.descriptorSets.swap(graphicsDescriptors);
    ret.compute.descriptorSets.swap(computeDescriptors);
  }

  ret.pushconsts.resize(state.pushConstSize);
  memcpy(ret.pushconsts.data(), state.pushconsts, state.pushConstSize);

  // General pipeline properties
  ret.compute.pipelineResourceId = rm->GetUnreplacedID(state.compute.pipeline);
  ret.graphics.pipelineResourceId = rm->GetUnreplacedID(state.graphics.pipeline);

  if(state.compute.pipeline != ResourceId() || state.compute.shaderObject)
  {
    const VulkanCreationInfo::Pipeline &p = c.m_Pipeline[state.compute.pipeline];

    ret.compute.pipelineComputeLayoutResourceId = p.compLayout;

    ret.compute.flags = p.flags;

    VKPipe::Shader &stage = ret.computeShader;

    int i = 5;    // 5 is the CS idx (VS, TCS, TES, GS, FS, CS)
    {
      stage.shaderObject = state.compute.shaderObject;

      const VulkanCreationInfo::ShaderEntry &shad =
          stage.shaderObject ? c.m_ShaderObject[state.shaderObjects[i]].shad : p.shaders[i];

      const rdcarray<VkPushConstantRange> &pushRanges =
          stage.shaderObject ? c.m_ShaderObject[state.shaderObjects[i]].pushRanges
                             : c.m_PipelineLayout[p.compLayout].pushRanges;

      stage.resourceId = rm->GetUnreplacedID(shad.module);
      stage.entryPoint = shad.entryPoint;

      stage.stage = ShaderStage::Compute;
      if(shad.refl)
        stage.reflection = shad.refl;

      stage.pushConstantRangeByteOffset = stage.pushConstantRangeByteSize = 0;
      for(const VkPushConstantRange &pr : pushRanges)
      {
        if(pr.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
        {
          stage.pushConstantRangeByteOffset = pr.offset;
          stage.pushConstantRangeByteSize = pr.size;
          break;
        }
      }

      stage.requiredSubgroupSize = p.shaders[i].requiredSubgroupSize;

      stage.specializationData.clear();

      // set up the defaults
      if(shad.refl)
      {
        for(size_t cb = 0; cb < shad.refl->constantBlocks.size(); cb++)
        {
          if(shad.refl->constantBlocks[cb].compileConstants)
          {
            for(const ShaderConstant &sc : shad.refl->constantBlocks[cb].variables)
            {
              stage.specializationData.resize_for_index(sc.byteOffset + sizeof(uint64_t));
              memcpy(stage.specializationData.data() + sc.byteOffset, &sc.defaultValue,
                     sizeof(uint64_t));
            }
            break;
          }
        }
      }

      // apply any specializations
      for(const SpecConstant &s : shad.specialization)
      {
        int32_t idx = shad.patchData->specIDs.indexOf(s.specID);

        if(idx == -1)
        {
          RDCWARN("Couldn't find offset for spec ID %u", s.specID);
          continue;
        }

        size_t offs = idx * sizeof(uint64_t);

        stage.specializationData.resize_for_index(offs + sizeof(uint64_t));
        memcpy(stage.specializationData.data() + offs, &s.value, s.dataSize);
      }
      if(shad.patchData)
        stage.specializationIds = shad.patchData->specIDs;
    }
  }
  else
  {
    ret.compute.pipelineComputeLayoutResourceId = ResourceId();
    ret.compute.flags = 0;
    ret.computeShader = VKPipe::Shader();
  }

  if(state.graphics.pipeline != ResourceId() || state.graphics.shaderObject)
  {
    const VulkanCreationInfo::Pipeline &p = c.m_Pipeline[state.graphics.pipeline];

    ret.graphics.pipelinePreRastLayoutResourceId = p.vertLayout;
    ret.graphics.pipelineFragmentLayoutResourceId = p.fragLayout;

    ret.graphics.flags = p.flags;

    // Input Assembly
    ret.inputAssembly.indexBuffer.resourceId = state.ibuffer.buf;
    ret.inputAssembly.indexBuffer.byteOffset = state.ibuffer.offs;
    ret.inputAssembly.indexBuffer.byteSize = state.ibuffer.size;
    ret.inputAssembly.indexBuffer.byteStride = state.ibuffer.bytewidth;
    ret.inputAssembly.primitiveRestartEnable = state.primRestartEnable != VK_FALSE;
    ret.inputAssembly.topology =
        MakePrimitiveTopology(state.primitiveTopology, state.patchControlPoints);

    // Vertex Input
    ret.vertexInput.attributes.resize(state.vertexAttributes.size());
    for(size_t i = 0; i < state.vertexAttributes.size(); i++)
    {
      ret.vertexInput.attributes[i].location = state.vertexAttributes[i].location;
      ret.vertexInput.attributes[i].binding = state.vertexAttributes[i].binding;
      ret.vertexInput.attributes[i].byteOffset = state.vertexAttributes[i].offset;
      ret.vertexInput.attributes[i].format = MakeResourceFormat(state.vertexAttributes[i].format);
    }

    ret.vertexInput.bindings.resize(state.vertexBindings.size());
    for(const VkVertexInputBindingDescription2EXT &b : state.vertexBindings)
    {
      ret.vertexInput.bindings.resize_for_index(b.binding);
      ret.vertexInput.bindings[b.binding].vertexBufferBinding = b.binding;
      ret.vertexInput.bindings[b.binding].perInstance = b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
      ret.vertexInput.bindings[b.binding].instanceDivisor = b.divisor;
    }

    ret.vertexInput.vertexBuffers.resize(state.vbuffers.size());
    for(size_t i = 0; i < state.vbuffers.size(); i++)
    {
      ret.vertexInput.vertexBuffers[i].resourceId = state.vbuffers[i].buf;
      ret.vertexInput.vertexBuffers[i].byteOffset = state.vbuffers[i].offs;
      ret.vertexInput.vertexBuffers[i].byteStride = (uint32_t)state.vbuffers[i].stride;
      ret.vertexInput.vertexBuffers[i].byteSize = (uint32_t)state.vbuffers[i].size;
    }

    // Shader Stages
    VKPipe::Shader *stages[] = {
        &ret.vertexShader,
        &ret.tessControlShader,
        &ret.tessEvalShader,
        &ret.geometryShader,
        &ret.fragmentShader,
        // compute
        NULL,
        &ret.taskShader,
        &ret.meshShader,
    };

    for(size_t i = 0; i < ARRAY_COUNT(stages); i++)
    {
      if(stages[i] == NULL)
        continue;

      stages[i]->shaderObject = state.graphics.shaderObject;

      const VulkanCreationInfo::ShaderEntry &shad =
          stages[i]->shaderObject ? c.m_ShaderObject[state.shaderObjects[i]].shad : p.shaders[i];

      const rdcarray<VkPushConstantRange> &pushRanges =
          stages[i]->shaderObject ? c.m_ShaderObject[state.shaderObjects[i]].pushRanges
                                  : c.m_PipelineLayout[p.vertLayout].pushRanges;

      stages[i]->resourceId = rm->GetUnreplacedID(shad.module);
      stages[i]->entryPoint = shad.entryPoint;

      stages[i]->stage = StageFromIndex(i);
      if(shad.refl)
        stages[i]->reflection = shad.refl;

      stages[i]->pushConstantRangeByteOffset = stages[i]->pushConstantRangeByteSize = 0;
      // don't have to handle separate vert/frag layouts as push constant ranges must be identical
      for(const VkPushConstantRange &pr : pushRanges)
      {
        if(pr.stageFlags & ShaderMaskFromIndex(i))
        {
          stages[i]->pushConstantRangeByteOffset = pr.offset;
          stages[i]->pushConstantRangeByteSize = pr.size;
          break;
        }
      }

      stages[i]->specializationData.clear();

      stages[i]->requiredSubgroupSize = p.shaders[i].requiredSubgroupSize;

      // set up the defaults
      if(shad.refl)
      {
        for(size_t cb = 0; cb < shad.refl->constantBlocks.size(); cb++)
        {
          if(shad.refl->constantBlocks[cb].compileConstants)
          {
            for(const ShaderConstant &sc : shad.refl->constantBlocks[cb].variables)
            {
              stages[i]->specializationData.resize_for_index(sc.byteOffset + sizeof(uint64_t));
              memcpy(stages[i]->specializationData.data() + sc.byteOffset, &sc.defaultValue,
                     sizeof(uint64_t));
            }
            break;
          }
        }
      }

      // apply any specializations
      for(const SpecConstant &s : shad.specialization)
      {
        int32_t idx = shad.patchData->specIDs.indexOf(s.specID);

        if(idx == -1)
        {
          RDCWARN("Couldn't find offset for spec ID %u", s.specID);
          continue;
        }

        size_t offs = idx * sizeof(uint64_t);

        stages[i]->specializationData.resize_for_index(offs + sizeof(uint64_t));
        memcpy(stages[i]->specializationData.data() + offs, &s.value, s.dataSize);
      }
      if(shad.patchData)
        stages[i]->specializationIds = shad.patchData->specIDs;
    }

    // Tessellation
    ret.tessellation.numControlPoints = p.patchControlPoints;

    ret.tessellation.domainOriginUpperLeft =
        state.domainOrigin == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT;

    ret.transformFeedback.rasterizedStream = state.rasterStream;

    // Transform feedback
    ret.transformFeedback.buffers.resize(state.xfbbuffers.size());
    for(size_t i = 0; i < state.xfbbuffers.size(); i++)
    {
      ret.transformFeedback.buffers[i].bufferResourceId = state.xfbbuffers[i].buf;
      ret.transformFeedback.buffers[i].byteOffset = state.xfbbuffers[i].offs;
      ret.transformFeedback.buffers[i].byteSize = state.xfbbuffers[i].size;

      ret.transformFeedback.buffers[i].active = false;
      ret.transformFeedback.buffers[i].counterBufferResourceId = ResourceId();
      ret.transformFeedback.buffers[i].counterBufferOffset = 0;

      if(i >= state.firstxfbcounter)
      {
        size_t xfb = i - state.firstxfbcounter;
        if(xfb < state.xfbcounters.size())
        {
          ret.transformFeedback.buffers[i].active = true;
          ret.transformFeedback.buffers[i].counterBufferResourceId = state.xfbcounters[xfb].buf;
          ret.transformFeedback.buffers[i].counterBufferOffset = state.xfbcounters[xfb].offs;
        }
      }
    }

    // Viewport/Scissors
    size_t numViewScissors = state.views.size();
    ret.viewportScissor.viewportScissors.resize(numViewScissors);
    for(size_t i = 0; i < numViewScissors; i++)
    {
      if(i < state.views.size())
      {
        ret.viewportScissor.viewportScissors[i].vp.x = state.views[i].x;
        ret.viewportScissor.viewportScissors[i].vp.y = state.views[i].y;
        ret.viewportScissor.viewportScissors[i].vp.width = state.views[i].width;
        ret.viewportScissor.viewportScissors[i].vp.height = state.views[i].height;
        ret.viewportScissor.viewportScissors[i].vp.minDepth = state.views[i].minDepth;
        ret.viewportScissor.viewportScissors[i].vp.maxDepth = state.views[i].maxDepth;
      }
      else
      {
        RDCEraseEl(ret.viewportScissor.viewportScissors[i].vp);
      }

      if(i < state.scissors.size())
      {
        ret.viewportScissor.viewportScissors[i].scissor.x = state.scissors[i].offset.x;
        ret.viewportScissor.viewportScissors[i].scissor.y = state.scissors[i].offset.y;
        ret.viewportScissor.viewportScissors[i].scissor.width = state.scissors[i].extent.width;
        ret.viewportScissor.viewportScissors[i].scissor.height = state.scissors[i].extent.height;
      }
      else
      {
        RDCEraseEl(ret.viewportScissor.viewportScissors[i].scissor);
      }
    }

    {
      ret.viewportScissor.discardRectangles.resize(p.discardRectangles.size());
      for(size_t i = 0; i < p.discardRectangles.size() && i < state.discardRectangles.size(); i++)
      {
        ret.viewportScissor.discardRectangles[i].x = state.discardRectangles[i].offset.x;
        ret.viewportScissor.discardRectangles[i].y = state.discardRectangles[i].offset.y;
        ret.viewportScissor.discardRectangles[i].width = state.discardRectangles[i].extent.width;
        ret.viewportScissor.discardRectangles[i].height = state.discardRectangles[i].extent.height;
      }

      ret.viewportScissor.discardRectanglesExclusive =
          (p.discardMode == VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT);
    }

    {
      ret.viewportScissor.depthNegativeOneToOne = state.negativeOneToOne != VK_FALSE;
    }

    // Rasterizer
    ret.rasterizer.depthClampEnable = state.depthClampEnable != VK_FALSE;
    ret.rasterizer.depthClipEnable = state.depthClipEnable != VK_FALSE;
    ret.rasterizer.rasterizerDiscardEnable = state.rastDiscardEnable != VK_FALSE;
    ret.rasterizer.frontCCW = state.frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE;

    ret.rasterizer.conservativeRasterization = ConservativeRaster::Disabled;
    switch(state.conservativeRastMode)
    {
      case VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT:
        ret.rasterizer.conservativeRasterization = ConservativeRaster::Underestimate;
        break;
      case VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT:
        ret.rasterizer.conservativeRasterization = ConservativeRaster::Overestimate;
        break;
      default: break;
    }

    ret.rasterizer.pipelineShadingRate = {state.pipelineShadingRate.width,
                                          state.pipelineShadingRate.height};

    ShadingRateCombiner combiners[2] = {};
    for(int i = 0; i < 2; i++)
    {
      switch(state.shadingRateCombiners[i])
      {
        default:
        case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR:
          combiners[i] = ShadingRateCombiner::Keep;
          break;
        case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR:
          combiners[i] = ShadingRateCombiner::Replace;
          break;
        case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR:
          combiners[i] = ShadingRateCombiner::Min;
          break;
        case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR:
          combiners[i] = ShadingRateCombiner::Max;
          break;
        case VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR:
          combiners[i] = ShadingRateCombiner::Multiply;
          break;
      }
    }
    ret.rasterizer.shadingRateCombiners = {combiners[0], combiners[1]};

    ret.rasterizer.lineRasterMode = LineRaster::Default;

    // "VK_LINE_RASTERIZATION_MODE_DEFAULT is equivalent to
    // VK_LINE_RASTERIZATION_MODE_RECTANGULAR if VkPhysicalDeviceLimits::strictLines is VK_TRUE"
    if(m_pDriver->GetDeviceProps().limits.strictLines)
      ret.rasterizer.lineRasterMode = LineRaster::Rectangular;

    switch(state.lineRasterMode)
    {
      case VK_LINE_RASTERIZATION_MODE_RECTANGULAR:
        ret.rasterizer.lineRasterMode = LineRaster::Rectangular;
        break;
      case VK_LINE_RASTERIZATION_MODE_BRESENHAM:
        ret.rasterizer.lineRasterMode = LineRaster::Bresenham;
        break;
      case VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH:
        ret.rasterizer.lineRasterMode = LineRaster::RectangularSmooth;
        break;
      default: break;
    }

    ret.rasterizer.lineStippleFactor = 0;    // stippled line disable
    ret.rasterizer.lineStipplePattern = 0;

    if(state.stippledLineEnable)
    {
      ret.rasterizer.lineStippleFactor = state.stippleFactor;
      ret.rasterizer.lineStipplePattern = state.stipplePattern;
    }

    ret.rasterizer.extraPrimitiveOverestimationSize = state.primOverestimationSize;

    switch(state.polygonMode)
    {
      case VK_POLYGON_MODE_POINT: ret.rasterizer.fillMode = FillMode::Point; break;
      case VK_POLYGON_MODE_LINE: ret.rasterizer.fillMode = FillMode::Wireframe; break;
      case VK_POLYGON_MODE_FILL: ret.rasterizer.fillMode = FillMode::Solid; break;
      default:
        ret.rasterizer.fillMode = FillMode::Solid;
        RDCERR("Unexpected value for FillMode %x", state.polygonMode);
        break;
    }

    switch(state.cullMode)
    {
      case VK_CULL_MODE_NONE: ret.rasterizer.cullMode = CullMode::NoCull; break;
      case VK_CULL_MODE_FRONT_BIT: ret.rasterizer.cullMode = CullMode::Front; break;
      case VK_CULL_MODE_BACK_BIT: ret.rasterizer.cullMode = CullMode::Back; break;
      case VK_CULL_MODE_FRONT_AND_BACK: ret.rasterizer.cullMode = CullMode::FrontAndBack; break;
      default:
        ret.rasterizer.cullMode = CullMode::NoCull;
        RDCERR("Unexpected value for CullMode %x", state.cullMode);
        break;
    }

    ret.rasterizer.provokingVertexFirst =
        state.provokingVertexMode == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;

    ret.rasterizer.depthBiasEnable = state.depthBiasEnable != VK_FALSE;
    ret.rasterizer.depthBias = state.bias.depth;
    ret.rasterizer.depthBiasClamp = state.bias.biasclamp;
    ret.rasterizer.slopeScaledDepthBias = state.bias.slope;
    ret.rasterizer.lineWidth = state.lineWidth;

    // MSAA
    ret.multisample.rasterSamples = state.rastSamples;
    ret.multisample.sampleShadingEnable = p.sampleShadingEnable;
    ret.multisample.minSampleShading = p.minSampleShading;
    ret.multisample.sampleMask = state.sampleMask[0];

    ret.multisample.sampleLocations.customLocations.clear();
    if(state.sampleLocEnable)
    {
      ret.multisample.sampleLocations.gridWidth = state.sampleLocations.gridSize.width;
      ret.multisample.sampleLocations.gridHeight = state.sampleLocations.gridSize.height;
      ret.multisample.sampleLocations.customLocations.reserve(state.sampleLocations.locations.size());
      for(const VkSampleLocationEXT &loc : state.sampleLocations.locations)
      {
        ret.multisample.sampleLocations.customLocations.push_back({loc.x, loc.y, 0.0f, 0.0f});
      }
    }

    // Color Blend
    ret.colorBlend.alphaToCoverageEnable = state.alphaToCoverageEnable != VK_FALSE;
    ret.colorBlend.alphaToOneEnable = state.alphaToOneEnable != VK_FALSE;

    // find size if no static pipeline state
    size_t numAttach = RDCMAX(state.colorBlendEnable.size(), state.colorBlendEquation.size());
    numAttach = RDCMAX(numAttach, state.colorWriteEnable.size());
    numAttach = RDCMAX(numAttach, state.colorWriteMask.size());

    ret.colorBlend.blends.resize(numAttach);

    for(size_t i = 0; i < numAttach; i++)
    {
      ret.colorBlend.blends[i].enabled =
          (i < state.colorBlendEnable.size()) ? state.colorBlendEnable[i] != VK_FALSE : VK_FALSE;

      // due to shared structs, this is slightly duplicated - Vulkan doesn't have separate states
      // for logic operations
      ret.colorBlend.blends[i].logicOperationEnabled = state.logicOpEnable != VK_FALSE;
      ret.colorBlend.blends[i].logicOperation = MakeLogicOp(state.logicOp);

      if(ret.colorBlend.blends[i].enabled && i < state.colorBlendEquation.size())
      {
        ret.colorBlend.blends[i].colorBlend.source =
            MakeBlendMultiplier(state.colorBlendEquation[i].srcColorBlendFactor);
        ret.colorBlend.blends[i].colorBlend.destination =
            MakeBlendMultiplier(state.colorBlendEquation[i].dstColorBlendFactor);
        ret.colorBlend.blends[i].colorBlend.operation =
            MakeBlendOp(state.colorBlendEquation[i].colorBlendOp);

        ret.colorBlend.blends[i].alphaBlend.source =
            MakeBlendMultiplier(state.colorBlendEquation[i].srcAlphaBlendFactor);
        ret.colorBlend.blends[i].alphaBlend.destination =
            MakeBlendMultiplier(state.colorBlendEquation[i].dstAlphaBlendFactor);
        ret.colorBlend.blends[i].alphaBlend.operation =
            MakeBlendOp(state.colorBlendEquation[i].alphaBlendOp);
      }
      else
      {
        ret.colorBlend.blends[i].colorBlend.source = MakeBlendMultiplier(VK_BLEND_FACTOR_ZERO);
        ret.colorBlend.blends[i].colorBlend.destination = MakeBlendMultiplier(VK_BLEND_FACTOR_ZERO);
        ret.colorBlend.blends[i].colorBlend.operation = MakeBlendOp(VK_BLEND_OP_ADD);
        ret.colorBlend.blends[i].alphaBlend.source = MakeBlendMultiplier(VK_BLEND_FACTOR_ZERO);
        ret.colorBlend.blends[i].alphaBlend.destination = MakeBlendMultiplier(VK_BLEND_FACTOR_ZERO);
        ret.colorBlend.blends[i].alphaBlend.operation = MakeBlendOp(VK_BLEND_OP_ADD);
      }

      ret.colorBlend.blends[i].writeMask =
          (i < state.colorWriteMask.size()) ? (uint8_t)state.colorWriteMask[i] : 0;

      if(i < state.colorWriteEnable.size() && !state.colorWriteEnable[i])
        ret.colorBlend.blends[i].writeMask = 0;
    }

    ret.colorBlend.blendFactor = state.blendConst;

    // Depth Stencil
    ret.depthStencil.depthTestEnable = state.depthTestEnable != VK_FALSE;
    ret.depthStencil.depthWriteEnable = state.depthWriteEnable != VK_FALSE;
    ret.depthStencil.depthBoundsEnable = state.depthBoundsTestEnable != VK_FALSE;
    ret.depthStencil.depthFunction = MakeCompareFunc(state.depthCompareOp);
    ret.depthStencil.stencilTestEnable = state.stencilTestEnable != VK_FALSE;

    ret.depthStencil.frontFace.passOperation = MakeStencilOp(state.front.passOp);
    ret.depthStencil.frontFace.failOperation = MakeStencilOp(state.front.failOp);
    ret.depthStencil.frontFace.depthFailOperation = MakeStencilOp(state.front.depthFailOp);
    ret.depthStencil.frontFace.function = MakeCompareFunc(state.front.compareOp);

    ret.depthStencil.backFace.passOperation = MakeStencilOp(state.back.passOp);
    ret.depthStencil.backFace.failOperation = MakeStencilOp(state.back.failOp);
    ret.depthStencil.backFace.depthFailOperation = MakeStencilOp(state.back.depthFailOp);
    ret.depthStencil.backFace.function = MakeCompareFunc(state.back.compareOp);

    ret.depthStencil.minDepthBounds = state.mindepth;
    ret.depthStencil.maxDepthBounds = state.maxdepth;

    ret.depthStencil.frontFace.reference = state.front.ref;
    ret.depthStencil.frontFace.compareMask = state.front.compare;
    ret.depthStencil.frontFace.writeMask = state.front.write;

    ret.depthStencil.backFace.reference = state.back.ref;
    ret.depthStencil.backFace.compareMask = state.back.compare;
    ret.depthStencil.backFace.writeMask = state.back.write;
  }
  else
  {
    ret.graphics.pipelinePreRastLayoutResourceId = ResourceId();
    ret.graphics.pipelineFragmentLayoutResourceId = ResourceId();

    ret.graphics.flags = 0;

    ret.vertexInput.attributes.clear();
    ret.vertexInput.bindings.clear();
    ret.vertexInput.vertexBuffers.clear();

    VKPipe::Shader *stages[] = {
        &ret.vertexShader,   &ret.tessControlShader, &ret.tessEvalShader, &ret.geometryShader,
        &ret.fragmentShader, &ret.taskShader,        &ret.meshShader,
    };

    for(size_t i = 0; i < ARRAY_COUNT(stages); i++)
      *stages[i] = VKPipe::Shader();

    ret.viewportScissor.viewportScissors.clear();
    ret.viewportScissor.discardRectangles.clear();
    ret.viewportScissor.discardRectanglesExclusive = true;
    ret.viewportScissor.depthNegativeOneToOne = false;

    ret.colorBlend.blends.clear();
  }

  if(state.dynamicRendering.active)
  {
    VKPipe::RenderPass &rpState = ret.currentPass.renderpass;
    VKPipe::Framebuffer &fbState = ret.currentPass.framebuffer;
    const VulkanRenderState::DynamicRendering &dyn = state.dynamicRendering;

    rpState.dynamic = true;
    rpState.suspended = dyn.suspended;
    rpState.feedbackLoop = false;
    rpState.resourceId = ResourceId();
    rpState.subpass = 0;
    rpState.fragmentDensityOffsets.clear();
    rpState.tileOnlyMSAASampleCount = dyn.tileOnlyMSAASampleCount;

    fbState.resourceId = ResourceId();
    // dynamic rendering does not provide a framebuffer dimension, it's implicit from the image
    // views
    fbState.width = 0;
    fbState.height = 0;
    fbState.layers = dyn.layerCount;

    fbState.attachments.clear();
    rpState.inputAttachments.clear();
    rpState.colorAttachments.clear();
    rpState.resolveAttachments.clear();

    size_t attIdx = 0;
    for(size_t i = 0; i < dyn.color.size(); i++)
    {
      fbState.attachments.push_back({});

      ResourceId viewid = GetResID(dyn.color[i].imageView);
      if(state.dynamicRendering.beginCustomResolve &&
         (dyn.color[i].resolveMode & VK_RESOLVE_MODE_CUSTOM_BIT_EXT))
        viewid = GetResID(dyn.color[i].resolveImageView);

      if(viewid != ResourceId())
      {
        fbState.attachments.back().view = viewid;
        ret.currentPass.framebuffer.attachments[attIdx].resource = c.m_ImageView[viewid].image;

        fbState.attachments.back().format = MakeResourceFormat(c.m_ImageView[viewid].format);
        fbState.attachments.back().firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
        fbState.attachments.back().firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
        fbState.attachments.back().numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
        fbState.attachments.back().numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

        Convert(fbState.attachments.back().swizzle, c.m_ImageView[viewid].componentMapping);
      }
      else
      {
        fbState.attachments.back().view = ResourceId();
        fbState.attachments.back().resource = ResourceId();

        fbState.attachments.back().firstMip = 0;
        fbState.attachments.back().firstSlice = 0;
        fbState.attachments.back().numMips = 1;
        fbState.attachments.back().numSlices = 1;
      }

      rpState.colorAttachments.push_back(uint32_t(attIdx++));

      if((dyn.color[i].resolveMode != VK_RESOLVE_MODE_NONE) &&
         !(dyn.color[i].resolveMode & VK_RESOLVE_MODE_CUSTOM_BIT_EXT) &&
         (dyn.color[i].resolveImageView != VK_NULL_HANDLE))
      {
        fbState.attachments.push_back({});

        viewid = GetResID(dyn.color[i].resolveImageView);

        fbState.attachments.back().view = viewid;
        ret.currentPass.framebuffer.attachments[attIdx].resource = c.m_ImageView[viewid].image;

        fbState.attachments.back().format = MakeResourceFormat(c.m_ImageView[viewid].format);
        fbState.attachments.back().firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
        fbState.attachments.back().firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
        fbState.attachments.back().numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
        fbState.attachments.back().numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

        Convert(fbState.attachments.back().swizzle, c.m_ImageView[viewid].componentMapping);

        rpState.resolveAttachments.push_back(uint32_t(attIdx++));
      }
    }

    if(dyn.depth.imageView != VK_NULL_HANDLE || dyn.stencil.imageView != VK_NULL_HANDLE)
    {
      fbState.attachments.push_back({});

      ResourceId viewid = GetResID(dyn.depth.imageView);
      if(state.dynamicRendering.beginCustomResolve &&
         (dyn.depth.resolveMode & VK_RESOLVE_MODE_CUSTOM_BIT_EXT))
        viewid = GetResID(dyn.depth.resolveImageView);
      if(dyn.depth.imageView == VK_NULL_HANDLE)
      {
        viewid = GetResID(dyn.stencil.imageView);
        if(state.dynamicRendering.beginCustomResolve &&
           (dyn.stencil.resolveMode & VK_RESOLVE_MODE_CUSTOM_BIT_EXT))
          viewid = GetResID(dyn.stencil.resolveImageView);
      }

      fbState.attachments.back().view = viewid;
      ret.currentPass.framebuffer.attachments[attIdx].resource = c.m_ImageView[viewid].image;

      fbState.attachments.back().format = MakeResourceFormat(c.m_ImageView[viewid].format);
      fbState.attachments.back().firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
      fbState.attachments.back().firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
      fbState.attachments.back().numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
      fbState.attachments.back().numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

      Convert(fbState.attachments.back().swizzle, c.m_ImageView[viewid].componentMapping);

      rpState.depthstencilAttachment = int32_t(attIdx++);
    }
    else
    {
      rpState.depthstencilAttachment = -1;
    }

    if(dyn.fragmentDensityView != VK_NULL_HANDLE)
    {
      fbState.attachments.push_back({});

      ResourceId viewid = GetResID(dyn.fragmentDensityView);

      fbState.attachments.back().view = viewid;
      ret.currentPass.framebuffer.attachments[attIdx].resource = c.m_ImageView[viewid].image;

      fbState.attachments.back().format = MakeResourceFormat(c.m_ImageView[viewid].format);
      fbState.attachments.back().firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
      fbState.attachments.back().firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
      fbState.attachments.back().numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
      fbState.attachments.back().numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

      Convert(fbState.attachments.back().swizzle, c.m_ImageView[viewid].componentMapping);

      rpState.fragmentDensityAttachment = int32_t(attIdx++);
    }
    else
    {
      rpState.fragmentDensityAttachment = -1;
    }

    if(dyn.shadingRateView != VK_NULL_HANDLE)
    {
      fbState.attachments.push_back({});

      ResourceId viewid = GetResID(dyn.shadingRateView);

      fbState.attachments.back().view = viewid;
      ret.currentPass.framebuffer.attachments[attIdx].resource = c.m_ImageView[viewid].image;

      fbState.attachments.back().format = MakeResourceFormat(c.m_ImageView[viewid].format);
      fbState.attachments.back().firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
      fbState.attachments.back().firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
      fbState.attachments.back().numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
      fbState.attachments.back().numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

      Convert(fbState.attachments.back().swizzle, c.m_ImageView[viewid].componentMapping);

      rpState.shadingRateAttachment = int32_t(attIdx++);
      rpState.shadingRateTexelSize = {dyn.shadingRateTexelSize.width,
                                      dyn.shadingRateTexelSize.height};
    }
    else
    {
      rpState.shadingRateAttachment = -1;
      rpState.shadingRateTexelSize = {1, 1};
    }

    rpState.multiviews.clear();
    for(uint32_t v = 0; v < 32; v++)
    {
      if(dyn.viewMask & (1 << v))
        rpState.multiviews.push_back(v);
    }

    ret.currentPass.renderpass.colorAttachmentLocations = dyn.localRead.colorAttachmentLocations;
    ret.currentPass.renderpass.colorAttachmentInputIndices =
        dyn.localRead.colorAttachmentInputIndices;
    ret.currentPass.renderpass.isDepthInputAttachmentIndexImplicit =
        dyn.localRead.isDepthInputAttachmentIndexImplicit;
    ret.currentPass.renderpass.isStencilInputAttachmentIndexImplicit =
        dyn.localRead.isStencilInputAttachmentIndexImplicit;
    ret.currentPass.renderpass.depthInputAttachmentIndex = dyn.localRead.depthInputAttachmentIndex;
    ret.currentPass.renderpass.stencilInputAttachmentIndex =
        dyn.localRead.stencilInputAttachmentIndex;
  }
  else if(state.GetRenderPass() != ResourceId())
  {
    // Renderpass
    ret.currentPass.renderpass.dynamic = false;
    ret.currentPass.renderpass.resourceId = state.GetRenderPass();
    ret.currentPass.renderpass.subpass = state.subpass;

    ret.currentPass.renderpass.inputAttachments =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].inputAttachments;
    ret.currentPass.renderpass.colorAttachments =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].colorAttachments;
    ret.currentPass.renderpass.resolveAttachments =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].resolveAttachments;
    ret.currentPass.renderpass.depthstencilAttachment =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].depthstencilAttachment;
    ret.currentPass.renderpass.depthstencilResolveAttachment =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].depthstencilResolveAttachment;
    ret.currentPass.renderpass.fragmentDensityAttachment =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].fragmentDensityAttachment;
    ret.currentPass.renderpass.shadingRateAttachment =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].shadingRateAttachment;
    VkExtent2D texelSize =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].shadingRateTexelSize;
    ret.currentPass.renderpass.shadingRateTexelSize = {texelSize.width, texelSize.height};

    ret.currentPass.renderpass.multiviews =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].multiviews;
    ret.currentPass.renderpass.feedbackLoop =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].feedbackLoop;
    ret.currentPass.renderpass.tileOnlyMSAASampleCount =
        c.m_RenderPass[state.GetRenderPass()].subpasses[state.subpass].tileOnlyMSAASampleCount;

    ResourceId fb = state.GetFramebuffer();

    ret.currentPass.framebuffer.resourceId = fb;

    if(fb != ResourceId())
    {
      ret.currentPass.framebuffer.width = c.m_Framebuffer[fb].width;
      ret.currentPass.framebuffer.height = c.m_Framebuffer[fb].height;
      ret.currentPass.framebuffer.layers = c.m_Framebuffer[fb].layers;

      ret.currentPass.framebuffer.attachments.resize(c.m_Framebuffer[fb].attachments.size());
      for(size_t i = 0; i < c.m_Framebuffer[fb].attachments.size(); i++)
      {
        ResourceId viewid = state.GetFramebufferAttachments()[i];

        if(viewid != ResourceId())
        {
          ret.currentPass.framebuffer.attachments[i].view = viewid;
          ret.currentPass.framebuffer.attachments[i].resource = c.m_ImageView[viewid].image;

          ret.currentPass.framebuffer.attachments[i].format =
              MakeResourceFormat(c.m_ImageView[viewid].format);
          ret.currentPass.framebuffer.attachments[i].firstMip =
              c.m_ImageView[viewid].range.baseMipLevel & 0xff;
          ret.currentPass.framebuffer.attachments[i].firstSlice =
              c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
          ret.currentPass.framebuffer.attachments[i].numMips =
              c.m_ImageView[viewid].range.levelCount & 0xff;
          ret.currentPass.framebuffer.attachments[i].numSlices =
              c.m_ImageView[viewid].range.layerCount & 0xffff;

          Convert(ret.currentPass.framebuffer.attachments[i].swizzle,
                  c.m_ImageView[viewid].componentMapping);
        }
        else
        {
          ret.currentPass.framebuffer.attachments[i].view = ResourceId();
          ret.currentPass.framebuffer.attachments[i].resource = ResourceId();

          ret.currentPass.framebuffer.attachments[i].firstMip = 0;
          ret.currentPass.framebuffer.attachments[i].firstSlice = 0;
          ret.currentPass.framebuffer.attachments[i].numMips = 1;
          ret.currentPass.framebuffer.attachments[i].numSlices = 1;
        }
      }
    }
    else
    {
      ret.currentPass.framebuffer.width = 0;
      ret.currentPass.framebuffer.height = 0;
      ret.currentPass.framebuffer.layers = 0;
    }

    ret.currentPass.renderpass.fragmentDensityOffsets.resize(state.fragmentDensityMapOffsets.size());
    for(size_t i = 0; i < state.fragmentDensityMapOffsets.size(); i++)
    {
      const VkOffset2D &o = state.fragmentDensityMapOffsets[i];
      ret.currentPass.renderpass.fragmentDensityOffsets[i] = Offset(o.x, o.y);
    }
  }
  else
  {
    ret.currentPass.renderpass.resourceId = ResourceId();
    ret.currentPass.renderpass.subpass = 0;
    ret.currentPass.renderpass.inputAttachments.clear();
    ret.currentPass.renderpass.colorAttachments.clear();
    ret.currentPass.renderpass.resolveAttachments.clear();
    ret.currentPass.renderpass.fragmentDensityOffsets.clear();
    ret.currentPass.renderpass.depthstencilAttachment = -1;
    ret.currentPass.renderpass.depthstencilResolveAttachment = -1;
    ret.currentPass.renderpass.fragmentDensityAttachment = -1;
    ret.currentPass.renderpass.shadingRateAttachment = -1;
    ret.currentPass.renderpass.shadingRateTexelSize = {1, 1};
    ret.currentPass.renderpass.tileOnlyMSAASampleCount = 0;

    ret.currentPass.framebuffer.resourceId = ResourceId();
    ret.currentPass.framebuffer.attachments.clear();
  }

  if(state.GetRenderPass() != ResourceId() || (state.dynamicRendering.active))
  {
    ret.currentPass.renderArea.x = state.renderArea.offset.x;
    ret.currentPass.renderArea.y = state.renderArea.offset.y;
    ret.currentPass.renderArea.width = state.renderArea.extent.width;
    ret.currentPass.renderArea.height = state.renderArea.extent.height;
  }

  ret.currentPass.colorFeedbackAllowed = (state.feedbackAspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
  ret.currentPass.depthFeedbackAllowed = (state.feedbackAspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  ret.currentPass.stencilFeedbackAllowed = (state.feedbackAspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;

  // Descriptor sets
  ret.graphics.descriptorSets.resize(state.graphics.descSets.size());
  ret.compute.descriptorSets.resize(state.compute.descSets.size());

  // store dynamic offsets
  {
    rdcarray<VKPipe::DescriptorSet> *dsts[] = {
        &ret.graphics.descriptorSets,
        &ret.compute.descriptorSets,
    };

    const rdcarray<VulkanStatePipeline::DescriptorAndOffsets> *srcs[] = {
        &state.graphics.descSets,
        &state.compute.descSets,
    };

    for(size_t p = 0; p < ARRAY_COUNT(srcs); p++)
    {
      for(size_t i = 0; i < srcs[p]->size(); i++)
      {
        const VulkanStatePipeline::DescriptorAndOffsets &srcData = srcs[p]->at(i);
        ResourceId sourceSet = srcData.descSet;
        const uint32_t *srcOffset = srcData.offsets.begin();
        VKPipe::DescriptorSet &destSet = dsts[p]->at(i);

        destSet.dynamicOffsets.clear();

        // this could be either an unbound set, or descriptor buffers (which can't use dynamic offsets anyway)
        if(sourceSet == ResourceId())
          continue;

        destSet.dynamicOffsets.reserve(srcData.offsets.size());

        VKPipe::DynamicOffset dynOffset;

        const WrappedVulkan::DescriptorSetInfo &descSetState =
            m_pDriver->m_DescriptorSetState[sourceSet];
        const DescriptorSetSlot *first =
            descSetState.data.binds.empty() ? NULL : descSetState.data.binds[0];
        for(size_t b = 0; b < descSetState.data.binds.size(); b++)
        {
          const DescSetLayout::Binding &layoutBind =
              c.m_DescSetLayout[descSetState.layout].bindings[b];

          if(layoutBind.layoutDescType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
             layoutBind.layoutDescType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            continue;

          uint64_t descriptorByteOffset = descSetState.data.binds[b] - first;

          // inline UBOs aren't dynamic and variable size can't be used with dynamic buffers, so the
          // count is what it is at definition time
          for(uint32_t a = 0; a < layoutBind.descriptorCount; a++)
          {
            dynOffset.descriptorByteOffset = descriptorByteOffset + a;
            dynOffset.dynamicBufferByteOffset = *srcOffset;
            srcOffset++;

            destSet.dynamicOffsets.push_back(dynOffset);
          }
        }
      }
    }
  }

  // store the sets and descriptor buffers themselves
  {
    rdcarray<VKPipe::DescriptorSet> *dsts[] = {
        &ret.graphics.descriptorSets,
        &ret.compute.descriptorSets,
    };

    const rdcarray<VulkanStatePipeline::DescriptorAndOffsets> *srcs[] = {
        &state.graphics.descSets,
        &state.compute.descSets,
    };

    const VKDynamicShaderFeedback &usage = m_BindlessFeedback[eventId];

    ret.shaderMessages = usage.messages;

    for(size_t p = 0; p < ARRAY_COUNT(srcs); p++)
    {
      for(size_t i = 0; i < srcs[p]->size(); i++)
      {
        const VulkanStatePipeline::DescriptorAndOffsets &setBindingInfo = (*srcs[p])[i];
        VKPipe::DescriptorSet &destSet = (*dsts[p])[i];

        if(setBindingInfo.descBufferIdx != ~0U)
        {
          destSet.descriptorSetResourceId = ResourceId();
          destSet.pushDescriptor = false;
          destSet.layoutResourceId = c.m_PipelineLayout[setBindingInfo.pipeLayout].descSetLayouts[i];

          destSet.dynamicOffsets.clear();

          destSet.descriptorBufferIndex = (int)setBindingInfo.descBufferIdx;
          destSet.descriptorBufferByteOffset = setBindingInfo.descBufferOffset;
          destSet.descriptorBufferEmbeddedSamplers = false;

          continue;
        }
        else if(setBindingInfo.descBufferEmbeddedSamplers)
        {
          destSet.descriptorSetResourceId = ResourceId();
          destSet.pushDescriptor = false;
          destSet.layoutResourceId = c.m_PipelineLayout[setBindingInfo.pipeLayout].descSetLayouts[i];

          destSet.dynamicOffsets.clear();

          destSet.descriptorBufferIndex = -1;
          destSet.descriptorBufferByteOffset = 0;
          destSet.descriptorBufferEmbeddedSamplers = true;

          continue;
        }

        ResourceId sourceSet = setBindingInfo.descSet;

        destSet.descriptorBufferIndex = -1;
        destSet.descriptorBufferByteOffset = 0;
        destSet.descriptorBufferEmbeddedSamplers = false;

        if(sourceSet == ResourceId())
        {
          destSet.descriptorSetResourceId = ResourceId();
          destSet.pushDescriptor = false;
          destSet.layoutResourceId = ResourceId();
          continue;
        }

        ResourceId layoutId = m_pDriver->m_DescriptorSetState[sourceSet].layout;

        destSet.descriptorSetResourceId = sourceSet;
        destSet.pushDescriptor = (c.m_DescSetLayout[layoutId].flags &
                                  VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);

        destSet.layoutResourceId = layoutId;
      }
    }

    ret.compute.descriptorBuffers.resize(state.descBufs.size());
    for(size_t i = 0; i < state.descBufs.size(); i++)
    {
      ret.compute.descriptorBuffers[i].resourceBuffer =
          (state.descBufs[i].usage & VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT) != 0;
      ret.compute.descriptorBuffers[i].samplerBuffer =
          (state.descBufs[i].usage & VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT) != 0;
      ret.compute.descriptorBuffers[i].pushDescriptor =
          (state.descBufs[i].usage & VK_BUFFER_USAGE_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT) != 0;
      ret.compute.descriptorBuffers[i].pushBuffer = state.descBufs[i].pushBuffer;

      ResourceId id;
      m_pDriver->GetResIDFromAddr(state.descBufs[i].address, id,
                                  ret.compute.descriptorBuffers[i].offset);
      ret.compute.descriptorBuffers[i].buffer = id;
    }

    // these are not actually pipeline specific but for organisation/ease we store them there
    ret.graphics.descriptorBuffers = ret.compute.descriptorBuffers;
  }

  // image layouts
  {
    size_t i = 0;
    ret.images.resize(m_pDriver->m_ImageStates.size());
    for(auto it = m_pDriver->m_ImageStates.begin(); it != m_pDriver->m_ImageStates.end(); ++it)
    {
      VKPipe::ImageData &img = ret.images[i];

      if(ResourceIDGen::IsReplayOnlyID(it->first))
        continue;

      img.resourceId = it->first;

      LockedConstImageStateRef imState = it->second.LockRead();
      img.layouts.resize(imState->subresourceStates.size());
      auto subIt = imState->subresourceStates.begin();
      for(size_t l = 0; l < img.layouts.size(); ++l, ++subIt)
      {
        img.layouts[l].name = ToStr(subIt->state().newLayout);
        img.layouts[l].baseMip = subIt->range().baseMipLevel;
        img.layouts[l].numMip = subIt->range().levelCount;
        img.layouts[l].baseLayer = subIt->range().baseArrayLayer;
        img.layouts[l].numLayer = subIt->range().layerCount;
      }

      if(img.layouts.empty())
      {
        img.layouts.push_back(VKPipe::ImageLayout());
        img.layouts[0].name = "Unknown";
      }

      i++;
    }

    ret.images.resize(i);
  }

  if(state.conditionalRendering.buffer != ResourceId())
  {
    ret.conditionalRendering.bufferId = state.conditionalRendering.buffer;
    ret.conditionalRendering.byteOffset = state.conditionalRendering.offset;
    ret.conditionalRendering.isInverted =
        state.conditionalRendering.flags == VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

    bytebuf data;
    GetBufferData(state.conditionalRendering.buffer, state.conditionalRendering.offset,
                  sizeof(uint32_t), data);

    uint32_t value;
    memcpy(&value, data.data(), sizeof(uint32_t));

    ret.conditionalRendering.isPassing = value != 0;

    if(ret.conditionalRendering.isInverted)
      ret.conditionalRendering.isPassing = !ret.conditionalRendering.isPassing;
  }
}

void VulkanReplay::FillSamplerDescriptor(SamplerDescriptor &dstel, const DescriptorSetSlot &srcel)
{
  VulkanCreationInfo &c = m_pDriver->m_CreationInfo;

  if(srcel.type == DescriptorSlotType::Sampler)
    dstel.type = DescriptorType::Sampler;
  else if(srcel.type == DescriptorSlotType::CombinedImageSampler)
    dstel.type = DescriptorType::ImageSampler;
  else
    return;

  if(srcel.sampler == ResourceId())
    return;

  const VulkanCreationInfo::Sampler &sampl = c.m_Sampler[srcel.sampler];

  dstel.object = srcel.sampler;

  // sampler info
  dstel.filter = MakeFilter(sampl.minFilter, sampl.magFilter, sampl.mipmapMode,
                            sampl.maxAnisotropy >= 1.0f, sampl.compareEnable, sampl.reductionMode);
  dstel.addressU = MakeAddressMode(sampl.address[0]);
  dstel.addressV = MakeAddressMode(sampl.address[1]);
  dstel.addressW = MakeAddressMode(sampl.address[2]);
  dstel.mipBias = sampl.mipLodBias;
  dstel.maxAnisotropy = sampl.maxAnisotropy;
  dstel.compareFunction = MakeCompareFunc(sampl.compareOp);
  dstel.minLOD = sampl.minLod;
  dstel.maxLOD = sampl.maxLod;
  MakeBorderColor(sampl.borderColor, dstel.borderColorValue.floatValue);
  dstel.borderColorType = CompType::Float;
  dstel.unnormalized = sampl.unnormalizedCoordinates;
  dstel.seamlessCubemaps = sampl.seamless;

  // immutable samplers set the offset to non-zero so that we can check it here without knowing what
  // layout this descriptor binding came from
  dstel.creationTimeConstant = srcel.offset != 0;

  if(sampl.ycbcr != ResourceId())
  {
    const VulkanCreationInfo::YCbCrSampler &ycbcr = c.m_YCbCrSampler[sampl.ycbcr];
    dstel.ycbcrSampler = sampl.ycbcr;

    dstel.ycbcrModel = ycbcr.ycbcrModel;
    dstel.ycbcrRange = ycbcr.ycbcrRange;
    Convert(dstel.swizzle, ycbcr.componentMapping);
    dstel.xChromaOffset = ycbcr.xChromaOffset;
    dstel.yChromaOffset = ycbcr.yChromaOffset;
    dstel.chromaFilter = ycbcr.chromaFilter;
    dstel.forceExplicitReconstruction = ycbcr.forceExplicitReconstruction;
  }
  else
  {
    Convert(dstel.swizzle, sampl.componentMapping);
    dstel.srgbBorder = sampl.srgbBorder;
  }

  if(sampl.customBorder)
  {
    if(sampl.borderColor == VK_BORDER_COLOR_INT_CUSTOM_EXT)
    {
      dstel.borderColorValue.uintValue = sampl.customBorderColor.uint32;
      dstel.borderColorType = CompType::UInt;
    }
    else
    {
      dstel.borderColorValue.floatValue = sampl.customBorderColor.float32;
    }
  }
}

void VulkanReplay::FillDescriptor(Descriptor &dstel, const DescriptorSetSlot &srcel)
{
  DescriptorSlotType descriptorType = srcel.type;

  VulkanCreationInfo &c = m_pDriver->m_CreationInfo;

  switch(descriptorType)
  {
    case DescriptorSlotType::Sampler: dstel.type = DescriptorType::Sampler; break;
    case DescriptorSlotType::CombinedImageSampler: dstel.type = DescriptorType::ImageSampler; break;
    case DescriptorSlotType::SampledImage: dstel.type = DescriptorType::Image; break;
    case DescriptorSlotType::StorageImage: dstel.type = DescriptorType::ReadWriteImage; break;
    case DescriptorSlotType::UniformTexelBuffer: dstel.type = DescriptorType::TypedBuffer; break;
    case DescriptorSlotType::StorageTexelBuffer:
      dstel.type = DescriptorType::ReadWriteTypedBuffer;
      break;
    case DescriptorSlotType::UniformBuffer: dstel.type = DescriptorType::ConstantBuffer; break;
    case DescriptorSlotType::StorageBuffer: dstel.type = DescriptorType::ReadWriteBuffer; break;
    case DescriptorSlotType::UniformBufferDynamic:
      dstel.type = DescriptorType::ConstantBuffer;
      break;
    case DescriptorSlotType::StorageBufferDynamic:
      dstel.type = DescriptorType::ReadWriteBuffer;
      break;
    case DescriptorSlotType::AccelerationStructure:
      dstel.type = DescriptorType::AccelerationStructure;
      break;
    case DescriptorSlotType::InputAttachment: dstel.type = DescriptorType::Image; break;
    case DescriptorSlotType::InlineBlock: dstel.type = DescriptorType::ConstantBuffer; break;
    case DescriptorSlotType::Unwritten:
    case DescriptorSlotType::Count: dstel.type = DescriptorType::Unknown; break;
  }

  // now look at the 'base' type. Sampler is excluded from these ifs
  if(descriptorType == DescriptorSlotType::SampledImage ||
     descriptorType == DescriptorSlotType::CombinedImageSampler ||
     descriptorType == DescriptorSlotType::InputAttachment ||
     descriptorType == DescriptorSlotType::StorageImage)
  {
    ResourceId viewid = srcel.resource;

    if(descriptorType == DescriptorSlotType::CombinedImageSampler)
    {
      dstel.secondary = srcel.sampler;
    }

    if(viewid != ResourceId())
    {
      dstel.view = viewid;
      dstel.resource = c.m_ImageView[viewid].image;
      dstel.format = MakeResourceFormat(c.m_ImageView[viewid].format);

      Convert(dstel.swizzle, c.m_ImageView[viewid].componentMapping);
      dstel.firstMip = c.m_ImageView[viewid].range.baseMipLevel & 0xff;
      dstel.firstSlice = c.m_ImageView[viewid].range.baseArrayLayer & 0xffff;
      dstel.numMips = c.m_ImageView[viewid].range.levelCount & 0xff;
      dstel.numSlices = c.m_ImageView[viewid].range.layerCount & 0xffff;

      if(c.m_ImageView[viewid].viewType == VK_IMAGE_VIEW_TYPE_3D)
        dstel.firstSlice = dstel.numSlices = 0;

      // cheeky hack, store image layout enum in byteOffset as it's not used for images
      dstel.byteOffset = convert(srcel.imageLayoutOrFormat);

      dstel.minLODClamp = c.m_ImageView[viewid].minLOD;

      switch(c.m_ImageView[viewid].viewType)
      {
        case VK_IMAGE_VIEW_TYPE_1D: dstel.textureType = TextureType::Texture1D; break;
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY: dstel.textureType = TextureType::Texture1DArray; break;
        case VK_IMAGE_VIEW_TYPE_2D:
        {
          if(c.m_Image[c.m_ImageView[viewid].image].samples > VK_SAMPLE_COUNT_1_BIT)
            dstel.textureType = TextureType::Texture2DMS;
          else
            dstel.textureType = TextureType::Texture2D;
          break;
        }
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        {
          if(c.m_Image[c.m_ImageView[viewid].image].samples > VK_SAMPLE_COUNT_1_BIT)
            dstel.textureType = TextureType::Texture2DMSArray;
          else
            dstel.textureType = TextureType::Texture2DArray;
          break;
        }
        case VK_IMAGE_VIEW_TYPE_3D: dstel.textureType = TextureType::Texture3D; break;
        case VK_IMAGE_VIEW_TYPE_CUBE: dstel.textureType = TextureType::TextureCube; break;
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
          dstel.textureType = TextureType::TextureCubeArray;
          break;
        case VK_IMAGE_VIEW_TYPE_MAX_ENUM: break;
      }
    }
    else
    {
      dstel.view = ResourceId();
      dstel.resource = ResourceId();
      dstel.firstMip = 0;
      dstel.firstSlice = 0;
      dstel.numMips = 1;
      dstel.numSlices = 1;
      dstel.minLODClamp = 0.0f;
    }
  }
  else if(descriptorType == DescriptorSlotType::UniformTexelBuffer ||
          descriptorType == DescriptorSlotType::StorageTexelBuffer)
  {
    dstel.view = ResourceId();
    dstel.resource = ResourceId();
    dstel.byteOffset = 0;
    dstel.byteSize = 0;

    if(srcel.resource != ResourceId())
    {
      // normal buffer view
      if(c.m_BufferView.find(srcel.resource) != c.m_BufferView.end())
      {
        ResourceId viewid = srcel.resource;

        dstel.view = viewid;
        dstel.resource = c.m_BufferView[viewid].buffer;
        dstel.byteOffset = c.m_BufferView[viewid].offset;
        dstel.format = MakeResourceFormat(c.m_BufferView[viewid].format);
        dstel.byteSize = c.m_BufferView[viewid].size;
      }
      // descriptor buffer directly-encoded buffer view
      else if(c.m_Buffer.find(srcel.resource) != c.m_Buffer.end())
      {
        dstel.view = ResourceId();
        dstel.resource = srcel.resource;
        dstel.byteOffset = srcel.offset;
        dstel.format = MakeResourceFormat(VkFormat(srcel.imageLayoutOrFormat));
        dstel.byteSize = srcel.range;
      }
    }
  }
  else if(descriptorType == DescriptorSlotType::InlineBlock)
  {
    dstel.view = ResourceId();
    dstel.resource = ResourceId();
    dstel.byteOffset = srcel.offset;
    dstel.byteSize = srcel.range;
    dstel.flags = DescriptorFlags::InlineData;
  }
  else if(descriptorType == DescriptorSlotType::StorageBuffer ||
          descriptorType == DescriptorSlotType::StorageBufferDynamic ||
          descriptorType == DescriptorSlotType::UniformBuffer ||
          descriptorType == DescriptorSlotType::UniformBufferDynamic)
  {
    dstel.view = ResourceId();

    if(srcel.resource != ResourceId())
      dstel.resource = srcel.resource;

    dstel.byteOffset = srcel.offset;
    dstel.byteSize = srcel.GetRange();
  }
  else if(descriptorType == DescriptorSlotType::AccelerationStructure)
  {
    dstel.view = ResourceId();

    if(srcel.resource != ResourceId())
    {
      dstel.resource = srcel.resource;
      dstel.byteSize = c.m_AccelerationStructure[srcel.resource].size;
    }
  }
}

rdcarray<Descriptor> VulkanReplay::GetDescriptors(ResourceId descriptorStore,
                                                  const rdcarray<DescriptorRange> &ranges)
{
  if(descriptorStore == ResourceId())
    return {};

  size_t count = 0;
  for(const DescriptorRange &r : ranges)
    count += r.count;
  rdcarray<Descriptor> ret;
  ret.resize(count);

  VulkanResourceManager *rm = m_pDriver->GetResourceManager();

  if(m_pDriver->m_InlineBuffers.find(descriptorStore) != m_pDriver->m_InlineBuffers.end())
  {
    size_t dst = 0;
    for(const DescriptorRange &r : ranges)
    {
      for(uint32_t i = 0; i < r.count; i++)
      {
        Descriptor &d = ret[dst++];

        d.type = DescriptorType::ConstantBuffer;
        d.resource = m_pDriver->m_InlineBuffers[descriptorStore];
        d.byteOffset = r.offset;
        d.byteSize = r.descriptorSize;
      }
    }

    return ret;
  }

  // specialisation constants 'descriptor' stored in a pipeline or shader object
  auto pipe = m_pDriver->m_CreationInfo.m_Pipeline.find(descriptorStore);
  auto shad = m_pDriver->m_CreationInfo.m_ShaderObject.find(descriptorStore);
  bool isShader = shad != m_pDriver->m_CreationInfo.m_ShaderObject.end();
  if(pipe != m_pDriver->m_CreationInfo.m_Pipeline.end() || isShader)
  {
    // should only be one descriptor referred here, but just munge them all to be the same
    for(Descriptor &d : ret)
    {
      d.type = DescriptorType::ConstantBuffer;
      d.flags = DescriptorFlags::InlineData;
      d.view = ResourceId();
      d.resource = descriptorStore;
      // specialisation constants implicitly always view the whole data, the shader reflection
      // offsets are absolute (by specialisation ID)
      d.byteOffset = 0;
      d.byteSize = isShader ? shad->second.virtualSpecialisationByteSize
                            : pipe->second.virtualSpecialisationByteSize;
    }

    return ret;
  }

  // push constants 'descriptor' stored in a command buffer
  if(m_pDriver->m_BakedCmdBufferInfo.find(descriptorStore) != m_pDriver->m_BakedCmdBufferInfo.end())
  {
    const VulkanRenderState &state = m_pDriver->m_RenderState;

    // should only be one descriptor referred here, but just munge them all to be the same
    for(Descriptor &d : ret)
    {
      d.type = DescriptorType::ConstantBuffer;
      d.flags = DescriptorFlags::InlineData;
      d.view = ResourceId();
      d.resource = descriptorStore;
      // push constants also implicitly always view the whole data, since the ranges specified in
      // the pipeline must match offsets declared in the shader
      d.byteOffset = 0;
      // we don't verify that the current command buffer is the one being requested - since push
      // constants are not valid outside of the current event. We just pretend that all push
      // constants are the same and mutable
      d.byteSize = state.pushConstSize;
    }

    return ret;
  }

  // check for a descriptor buffer
  if(WrappedVkBuffer::IsAlloc(rm->GetResource(descriptorStore)) &&
     (m_pDriver->m_CreationInfo.m_Buffer[descriptorStore].usage &
      (VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
       VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT)) != 0)
  {
    // we assume batched queries, so get the whole descriptor buffer at once
    bytebuf data;
    GetBufferData(descriptorStore, 0, 0, data);

    size_t dst = 0;
    for(const DescriptorRange &r : ranges)
    {
      DescriptorSetSlot tmp = {};

      byte *descriptor = data.data() + r.offset;

      for(uint32_t i = 0; i < r.count; i++)
      {
        if(r.type == DescriptorType::Sampler)
        {
          ret[dst].type = DescriptorType::Sampler;
        }
        else if(descriptor >= data.end())
        {
          // silently drop out of bounds descriptor reads
        }
        else
        {
          uint32_t size = m_pDriver->DescriptorDataSize(MakeVkDescriptorType(r.type, false));
          // should not be larger, only smaller with mutable descriptors
          RDCASSERT(size <= r.descriptorSize);
          m_pDriver->LookupDescriptor(descriptor, size, r.type, tmp);

          FillDescriptor(ret[dst], tmp);
        }

        dst++;
        descriptor += r.descriptorSize;
      }
    }

    return ret;
  }

  // check for descriptor buffer embedded samplers, which show up as entries in the set layout
  if(m_pDriver->m_CreationInfo.m_DescSetLayout.find(descriptorStore) !=
     m_pDriver->m_CreationInfo.m_DescSetLayout.end())
  {
    for(Descriptor &d : ret)
    {
      d.type = DescriptorType::Sampler;
    }
    return ret;
  }

  auto descit = m_pDriver->m_DescriptorSetState.find(descriptorStore);
  if(descit == m_pDriver->m_DescriptorSetState.end())
  {
    RDCERR("Invalid/unrecognised descriptor store %s", ToStr(descriptorStore).c_str());
    return ret;
  }

  const WrappedVulkan::DescriptorSetInfo &set = descit->second;

  size_t dst = 0;
  for(const DescriptorRange &r : ranges)
  {
    const DescriptorSetSlot *desc = set.data.binds.empty() ? NULL : set.data.binds[0];
    const DescriptorSetSlot *end = desc + set.data.totalDescriptorCount();

    RDCASSERT(r.offset >= set.data.inlineBytes.size());

    desc += (r.offset - set.data.inlineBytes.size());

    for(uint32_t i = 0; i < r.count; i++)
    {
      if(desc >= end)
      {
        // silently drop out of bounds descriptor reads
      }
      else if(desc->type == DescriptorSlotType::Sampler)
      {
        ret[dst].type = DescriptorType::Sampler;
      }
      else
      {
        FillDescriptor(ret[dst], *desc);

        if(ret[dst].flags & DescriptorFlags::InlineData)
        {
          // inline data stored in the descriptor set
          ret[dst].resource = descriptorStore;
        }
      }

      dst++;
      desc++;
    }
  }

  return ret;
}

rdcarray<SamplerDescriptor> VulkanReplay::GetSamplerDescriptors(ResourceId descriptorStore,
                                                                const rdcarray<DescriptorRange> &ranges)
{
  if(descriptorStore == ResourceId())
    return {};

  size_t count = 0;
  for(const DescriptorRange &r : ranges)
    count += r.count;
  rdcarray<SamplerDescriptor> ret;
  ret.resize(count);

  // specialisation constants 'descriptor' stored in a pipeline or shader object
  if(m_pDriver->m_CreationInfo.m_Pipeline.find(descriptorStore) !=
         m_pDriver->m_CreationInfo.m_Pipeline.end() ||
     m_pDriver->m_CreationInfo.m_ShaderObject.find(descriptorStore) !=
         m_pDriver->m_CreationInfo.m_ShaderObject.end())
  {
    // not sampler data
    return ret;
  }

  if(m_pDriver->m_InlineBuffers.find(descriptorStore) != m_pDriver->m_InlineBuffers.end())
  {
    // not sampler data
    return ret;
  }

  // push constants 'descriptor' stored in a command buffer
  if(m_pDriver->m_BakedCmdBufferInfo.find(descriptorStore) != m_pDriver->m_BakedCmdBufferInfo.end())
  {
    // not sampler data
    return ret;
  }

  // check for a descriptor buffer
  if(WrappedVkBuffer::IsAlloc(GetResourceManager()->GetResource(descriptorStore)) &&
     (m_pDriver->m_CreationInfo.m_Buffer[descriptorStore].usage &
      (VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
       VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT)) != 0)
  {
    // we assume batched queries, so get the whole descriptor buffer at once
    bytebuf data;
    GetBufferData(descriptorStore, 0, 0, data);

    size_t dst = 0;
    for(const DescriptorRange &r : ranges)
    {
      DescriptorSetSlot tmp = {};

      byte *descriptor = data.data() + r.offset;

      for(uint32_t i = 0; i < r.count; i++)
      {
        if(r.type != DescriptorType::Sampler && r.type != DescriptorType::ImageSampler)
        {
          ret[dst].type = r.type;
        }
        else if(descriptor >= data.end())
        {
          // silently drop out of bounds descriptor reads
        }
        else
        {
          uint32_t size = m_pDriver->DescriptorDataSize(MakeVkDescriptorType(r.type, false));
          // should not be larger, only smaller with mutable descriptors
          RDCASSERT(size <= r.descriptorSize);
          m_pDriver->LookupDescriptor(descriptor, size, r.type, tmp);

          FillSamplerDescriptor(ret[dst], tmp);
        }

        dst++;
        descriptor += r.descriptorSize;
      }
    }

    return ret;
  }

  // check for descriptor buffer embedded samplers, which show up as entries in the set layout
  if(m_pDriver->m_CreationInfo.m_DescSetLayout.find(descriptorStore) !=
     m_pDriver->m_CreationInfo.m_DescSetLayout.end())
  {
    const DescSetLayout &descLayout = m_pDriver->m_CreationInfo.m_DescSetLayout[descriptorStore];

    size_t dst = 0;
    for(const DescriptorRange &r : ranges)
    {
      DescriptorSetSlot tmp = {};

      for(uint32_t i = 0; i < r.count; i++)
      {
        const DescSetLayout::Binding &binding = descLayout.bindings[r.offset + i];

        if(binding.immutableSampler == NULL)
        {
          RDCWARN("Immutable sampler not found for binding %u", r.offset + i);
        }
        else
        {
          tmp.SetSampler(*binding.immutableSampler);

          FillSamplerDescriptor(ret[dst], tmp);
        }

        dst++;
      }
    }

    return ret;
  }

  auto descit = m_pDriver->m_DescriptorSetState.find(descriptorStore);
  if(descit == m_pDriver->m_DescriptorSetState.end())
  {
    RDCERR("Invalid/unrecognised descriptor store %s", ToStr(descriptorStore).c_str());
    return ret;
  }

  const WrappedVulkan::DescriptorSetInfo &set = descit->second;

  size_t dst = 0;
  for(const DescriptorRange &r : ranges)
  {
    const DescriptorSetSlot *desc = set.data.binds.empty() ? NULL : set.data.binds[0];
    const DescriptorSetSlot *end = desc + set.data.totalDescriptorCount();

    RDCASSERT(r.offset >= set.data.inlineBytes.size());

    desc += (r.offset - set.data.inlineBytes.size());

    for(uint32_t i = 0; i < r.count; i++)
    {
      if(desc >= end)
      {
        // silently drop out of bounds descriptor reads
      }
      else if(desc->type == DescriptorSlotType::Sampler ||
              desc->type == DescriptorSlotType::CombinedImageSampler)
      {
        FillSamplerDescriptor(ret[dst], *desc);
      }

      dst++;
      desc++;
    }
  }

  return ret;
}

rdcarray<DescriptorAccess> VulkanReplay::GetDescriptorAccess(uint32_t eventId)
{
  const VulkanRenderState &state = m_pDriver->m_RenderState;

  rdcarray<DescriptorAccess> ret;

  const ActionDescription *action = m_pDriver->GetAction(eventId);
  const bool compute = action && bool(action->flags & ActionFlags::Dispatch);

  if(state.graphics.pipeline != ResourceId())
    ret.append(m_pDriver->m_CreationInfo.m_Pipeline[state.graphics.pipeline].staticDescriptorAccess);

  if(state.compute.pipeline != ResourceId())
    ret.append(m_pDriver->m_CreationInfo.m_Pipeline[state.compute.pipeline].staticDescriptorAccess);

  if(state.graphics.shaderObject)
  {
    for(uint32_t i = 0; i < (uint32_t)ShaderStage::Count; i++)
    {
      if(i == (uint32_t)ShaderStage::Compute)
        continue;
      ResourceId shadid = state.shaderObjects[i];
      if(shadid != ResourceId())
        ret.append(m_pDriver->m_CreationInfo.m_ShaderObject[shadid].staticDescriptorAccess);
    }
  }

  if(state.compute.shaderObject && state.shaderObjects[(uint32_t)ShaderStage::Compute] != ResourceId())
    ret.append(m_pDriver->m_CreationInfo
                   .m_ShaderObject[state.shaderObjects[(uint32_t)ShaderStage::Compute]]
                   .staticDescriptorAccess);

  for(DescriptorAccess &access : ret)
  {
    if(access.descriptorStore == VulkanCreationInfo::pushConstantDescriptorStorage)
    {
      access.descriptorStore = m_pDriver->GetPushConstantCommandBuffer();
    }
    else
    {
      int setIdx = VulkanCreationInfo::descriptorSetStorage.indexOf(access.descriptorStore);
      int bufSetIdx = VulkanCreationInfo::descriptorBufferStorage.indexOf(access.descriptorStore);
      int inlinebufSetIdx = VulkanCreationInfo::inlineBufferStorage.indexOf(access.descriptorStore);
      if(setIdx >= 0)
      {
        const rdcarray<VulkanStatePipeline::DescriptorAndOffsets> &descSets =
            access.stage == ShaderStage::Compute ? state.compute.descSets : state.graphics.descSets;

        access.byteSize = 1;

        if(setIdx >= descSets.count())
        {
          RDCERR("Unbound descriptor set referenced in static usage");
        }
        else
        {
          access.descriptorStore = descSets[setIdx].descSet;
        }
      }
      else if(action == NULL || ((!compute && access.stage == ShaderStage::Compute) ||
                                 (compute && access.stage != ShaderStage::Compute)))
      {
        // descriptor buffer state can be temporarily invalid due to multiple stage binding and be
        // perturbed across stages if buffers are rebound without offsets or vice-versa, do not
        // display descriptor access for descriptor buffers if no action is selected, or the access
        // comes from the alternate pipeline
        access.descriptorStore = ResourceId();
      }
      else if(bufSetIdx >= 0 || inlinebufSetIdx >= 0)
      {
        const rdcarray<VulkanStatePipeline::DescriptorAndOffsets> &descSets =
            access.stage == ShaderStage::Compute ? state.compute.descSets : state.graphics.descSets;

        // one will be -1
        int i = RDCMAX(bufSetIdx, inlinebufSetIdx);

        if(i >= descSets.count())
        {
          RDCERR("Unbound descriptor set referenced in static usage");
        }
        else
        {
          const VulkanStatePipeline::DescriptorAndOffsets &bufSet = descSets[i];

          if(bufSet.descBufferEmbeddedSamplers)
          {
            access.descriptorStore =
                m_pDriver->m_CreationInfo.m_PipelineLayout[bufSet.pipeLayout].descSetLayouts[i];
            access.byteOffset = 0;
          }
          else if(bufSet.descBufferIdx >= state.descBufs.size())
          {
            access.descriptorStore = ResourceId();
          }
          else
          {
            ResourceId id;
            uint64_t offs = 0;
            m_pDriver->GetResIDFromAddr(state.descBufs[bufSet.descBufferIdx].address, id, offs);
            if(inlinebufSetIdx >= 0)
              access.descriptorStore = m_pDriver->m_CreationInfo.m_Buffer[id].inlineDescriptorId;
            else
              access.descriptorStore = id;
            access.byteOffset += uint32_t(offs + bufSet.descBufferOffset);
          }
        }
      }
    }

    if(access.descriptorStore == ResourceId())
      access = DescriptorAccess();
  }

  const VKDynamicShaderFeedback &usage = m_BindlessFeedback[eventId];

  if(usage.valid)
    ret.append(usage.access);

  // remove any invalid accesses
  ret.removeIf([](const DescriptorAccess &access) { return access.descriptorStore == ResourceId(); });

  return ret;
}

rdcarray<DescriptorLogicalLocation> VulkanReplay::GetDescriptorLocations(
    ResourceId descriptorStore, const rdcarray<DescriptorRange> &ranges)
{
  rdcarray<DescriptorLogicalLocation> ret;

  size_t count = 0;
  for(const DescriptorRange &r : ranges)
    count += r.count;
  ret.resize(count);

  // specialisation constants 'descriptor' stored in a pipeline or shader object
  auto pipe = m_pDriver->m_CreationInfo.m_Pipeline.find(descriptorStore);
  auto shad = m_pDriver->m_CreationInfo.m_ShaderObject.find(descriptorStore);
  if(pipe != m_pDriver->m_CreationInfo.m_Pipeline.end() ||
     shad != m_pDriver->m_CreationInfo.m_ShaderObject.end())
  {
    // should only be one descriptor referred here, but just munge them all to be the same
    for(DescriptorLogicalLocation &d : ret)
    {
      d.category = DescriptorCategory::ConstantBlock;
      d.fixedBindNumber = ~0U - 2;
      d.logicalBindName = "Specialization";
    }

    return ret;
  }

  // push constants 'descriptor' stored in a command buffer
  if(m_pDriver->m_BakedCmdBufferInfo.find(descriptorStore) != m_pDriver->m_BakedCmdBufferInfo.end())
  {
    // should only be one descriptor referred here, but just munge them all to be the same
    for(DescriptorLogicalLocation &d : ret)
    {
      d.category = DescriptorCategory::ConstantBlock;
      d.fixedBindNumber = ~0U - 1;
      d.logicalBindName = "Push constants";
    }

    return ret;
  }

  // check for descriptor buffer embedded samplers or descriptor buffers, which have no location names
  if(m_pDriver->m_CreationInfo.m_DescSetLayout.find(descriptorStore) !=
         m_pDriver->m_CreationInfo.m_DescSetLayout.end() ||
     m_pDriver->m_InlineBuffers.find(descriptorStore) != m_pDriver->m_InlineBuffers.end() ||
     (WrappedVkBuffer::IsAlloc(GetResourceManager()->GetResource(descriptorStore)) &&
      (m_pDriver->m_CreationInfo.m_Buffer[descriptorStore].usage &
       (VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT)) != 0))
  {
    return ret;
  }

  auto descit = m_pDriver->m_DescriptorSetState.find(descriptorStore);
  if(descit == m_pDriver->m_DescriptorSetState.end())
  {
    RDCERR("Invalid/unrecognised descriptor store %s", ToStr(descriptorStore).c_str());
    return ret;
  }

  const WrappedVulkan::DescriptorSetInfo &descState = descit->second;
  uint32_t varDescCount = descState.data.variableDescriptorCount;

  const DescSetLayout &descLayout = m_pDriver->m_CreationInfo.m_DescSetLayout[descState.layout];

  size_t dst = 0;
  for(const DescriptorRange &r : ranges)
  {
    uint32_t descriptorOffset = r.offset;

    const DescSetLayout::Binding *bind = descLayout.bindings.data();
    const DescSetLayout::Binding *firstBind = bind;
    const DescSetLayout::Binding *lastBind = bind + descLayout.bindings.size();

    RDCASSERT(descriptorOffset >= descLayout.inlineByteSize);

    for(uint32_t i = 0; i < r.count; i++, dst++, descriptorOffset++)
    {
      while(bind < lastBind &&
            descLayout.inlineByteSize + bind->elemOffset + bind->GetDescriptorCount(varDescCount) <=
                descriptorOffset)
        bind++;

      if(bind >= lastBind)
      {
        RDCERR("Ran off end of descriptor layout looking for matching offset");
        break;
      }

      DescriptorLogicalLocation &d = ret[dst];

      const DescriptorSetSlot *slot = descState.data.binds[0] + descriptorOffset;

      switch(slot->type)
      {
        case DescriptorSlotType::Sampler: d.category = DescriptorCategory::Sampler; break;
        case DescriptorSlotType::UniformBuffer:
        case DescriptorSlotType::InlineBlock:
        case DescriptorSlotType::UniformBufferDynamic:
        case DescriptorSlotType::SampledImage:
        case DescriptorSlotType::CombinedImageSampler:
        case DescriptorSlotType::UniformTexelBuffer:
        case DescriptorSlotType::InputAttachment:
        case DescriptorSlotType::AccelerationStructure:
          d.category = DescriptorCategory::ReadOnlyResource;
          break;
        case DescriptorSlotType::StorageBuffer:
        case DescriptorSlotType::StorageBufferDynamic:
        case DescriptorSlotType::StorageImage:
        case DescriptorSlotType::StorageTexelBuffer:
          d.category = DescriptorCategory::ReadWriteResource;
          break;
        case DescriptorSlotType::Unwritten:
        case DescriptorSlotType::Count: d.category = DescriptorCategory::Unknown; break;
      }

      if(bind->stageFlags == VK_SHADER_STAGE_ALL)
        d.stageMask = ShaderStageMask::All;
      else
        d.stageMask = (ShaderStageMask)bind->stageFlags;
      // we only have one bind number, for simplicity, so we put the bind here and omit the array
      // element entirely. Users that want to decode this are expected to either be aware of arrays
      // and determine that contiguous identical bind numbers are arrays, or display with the
      // logical name string below
      d.fixedBindNumber = uint32_t(bind - firstBind);
      if(bind->descriptorCount > 1 && bind->layoutDescType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
        d.logicalBindName = StringFormat::Fmt("%zu[%u]", size_t(bind - firstBind),
                                              descriptorOffset - bind->elemOffset);
      else
        d.logicalBindName = StringFormat::Fmt("%zu", size_t(bind - firstBind));
    }
  }

  return ret;
}

void VulkanReplay::FillCBufferVariables(ResourceId pipeline, ResourceId shader, ShaderStage stage,
                                        rdcstr entryPoint, uint32_t cbufSlot,
                                        rdcarray<ShaderVariable> &outvars, const bytebuf &data)
{
  auto it = m_pDriver->m_CreationInfo.m_ShaderModule.find(shader);

  if(it == m_pDriver->m_CreationInfo.m_ShaderModule.end())
  {
    RDCERR("Can't get shader details");
    return;
  }

  ShaderReflection &refl = *it->second.GetReflection(stage, entryPoint, pipeline).refl;

  if(cbufSlot >= (uint32_t)refl.constantBlocks.count())
  {
    RDCERR("Invalid cbuffer slot");
    return;
  }

  ConstantBlock &c = refl.constantBlocks[cbufSlot];

  if(c.bufferBacked)
  {
    // inline UBO data is already handled by having descriptors point at the appropriate 'offset' in
    // the descriptor set and GetBufferData has a special-case for it
    StandardFillCBufferVariables(refl.resourceId, c.variables, outvars, data);
  }
  else
  {
    // specialised path to display specialization constants
    if(c.compileConstants)
    {
      auto pipeIt = m_pDriver->m_CreationInfo.m_Pipeline.find(pipeline);

      if(pipeIt != m_pDriver->m_CreationInfo.m_Pipeline.end())
      {
        const VulkanCreationInfo::ShaderModuleReflection &reflection =
            it->second.GetReflection(stage, entryPoint, pipeline);
        const rdcarray<SpecConstant> &specInfo =
            pipeIt->second.shaders[reflection.stageIndex].specialization;

        FillSpecConstantVariables(refl.resourceId, reflection.patchData, c.variables, outvars,
                                  specInfo);
      }
    }
    else
    {
      bytebuf pushdata;
      pushdata.resize(sizeof(m_pDriver->m_RenderState.pushconsts));
      memcpy(&pushdata[0], m_pDriver->m_RenderState.pushconsts, pushdata.size());
      StandardFillCBufferVariables(refl.resourceId, c.variables, outvars, pushdata);
    }
  }
}

void VulkanReplay::PickPixel(ResourceId texture, uint32_t x, uint32_t y, const Subresource &sub,
                             CompType typeCast, float pixel[4])
{
  int oldW = m_DebugWidth, oldH = m_DebugHeight;

  m_DebugWidth = m_DebugHeight = 1;

  VulkanCreationInfo::Image &iminfo = m_pDriver->m_CreationInfo.m_Image[texture];
  LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(texture);
  if(!imageState)
  {
    RDCWARN("Could not find image info for image %s", ToStr(texture).c_str());
    return;
  }
  if(!imageState->isMemoryBound)
    return;

  bool isStencil = IsStencilFormat(iminfo.format);

  // do a second pass to render the stencil, if needed
  for(int pass = 0; pass < (isStencil ? 2 : 1); pass++)
  {
    // render picked pixel to readback F32 RGBA texture
    {
      TextureDisplay texDisplay;

      texDisplay.red = texDisplay.green = texDisplay.blue = texDisplay.alpha = true;
      texDisplay.hdrMultiplier = -1.0f;
      texDisplay.linearDisplayAsGamma = true;
      texDisplay.flipY = false;
      texDisplay.subresource = sub;
      texDisplay.customShaderId = ResourceId();
      texDisplay.overlay = DebugOverlay::NoOverlay;
      texDisplay.rangeMin = 0.0f;
      texDisplay.rangeMax = 1.0f;
      texDisplay.scale = 1.0f;
      texDisplay.resourceId = texture;
      texDisplay.typeCast = typeCast;
      texDisplay.rawOutput = true;

      uint32_t mipWidth = RDCMAX(1U, iminfo.extent.width >> sub.mip);
      uint32_t mipHeight = RDCMAX(1U, iminfo.extent.height >> sub.mip);

      texDisplay.xOffset = -(float(x) / float(mipWidth)) * iminfo.extent.width;
      texDisplay.yOffset = -(float(y) / float(mipHeight)) * iminfo.extent.height;

      // only render green (stencil) in second pass
      if(pass == 1)
      {
        texDisplay.green = true;
        texDisplay.red = texDisplay.blue = texDisplay.alpha = false;
      }

      VkClearValue clearval = {};
      VkRenderPassBeginInfo rpbegin = {
          VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
          NULL,
          Unwrap(m_PixelPick.RP),
          Unwrap(m_PixelPick.FB),
          {{
               0,
               0,
           },
           {1, 1}},
          1,
          &clearval,
      };

      RenderTextureInternal(texDisplay, *imageState, rpbegin,
                            eTexDisplay_32Render | eTexDisplay_MipShift);
    }

    VkDevice dev = m_pDriver->GetDev();
    VkCommandBuffer cmd = m_pDriver->GetNextCmd();
    const VkDevDispatchTable *vt = ObjDisp(dev);

    if(cmd == VK_NULL_HANDLE)
      return;

    VkResult vkr = VK_SUCCESS;

    {
      VkImageMemoryBarrier pickimBarrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                            NULL,
                                            0,
                                            0,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED,
                                            VK_QUEUE_FAMILY_IGNORED,
                                            Unwrap(m_PixelPick.Image),
                                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};

      // update image layout from color attachment to transfer source, with proper memory barriers
      pickimBarrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      pickimBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

      VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

      vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
      CHECK_VKR(m_pDriver, vkr);

      DoPipelineBarrier(cmd, 1, &pickimBarrier);
      pickimBarrier.oldLayout = pickimBarrier.newLayout;
      pickimBarrier.srcAccessMask = pickimBarrier.dstAccessMask;

      // do copy
      VkBufferImageCopy region = {
          0, 128, 1, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1},
      };
      vt->CmdCopyImageToBuffer(Unwrap(cmd), Unwrap(m_PixelPick.Image),
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               m_PixelPick.ReadbackBuffer.UnwrappedBuffer(), 1, &region);

      // update image layout back to color attachment
      pickimBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      pickimBarrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      DoPipelineBarrier(cmd, 1, &pickimBarrier);

      vt->EndCommandBuffer(Unwrap(cmd));
    }

    // submit cmds and wait for idle so we can readback
    m_pDriver->SubmitCmds();
    m_pDriver->FlushQ();

    float *pData = NULL;
    vkr = vt->MapMemory(Unwrap(dev), m_PixelPick.ReadbackBuffer.UnwrappedMemory(), 0, VK_WHOLE_SIZE,
                        0, (void **)&pData);
    CHECK_VKR(m_pDriver, vkr);
    if(vkr != VK_SUCCESS)
      return;
    if(!pData)
    {
      RDCERR("Manually reporting failed memory map");
      CHECK_VKR(m_pDriver, VK_ERROR_MEMORY_MAP_FAILED);
      return;
    }

    VkMappedMemoryRange range = {
        VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        NULL,
        m_PixelPick.ReadbackBuffer.UnwrappedMemory(),
        0,
        VK_WHOLE_SIZE,
    };

    vkr = vt->InvalidateMappedMemoryRanges(Unwrap(dev), 1, &range);
    CHECK_VKR(m_pDriver, vkr);

    RDCASSERT(pData != NULL);

    if(pData == NULL)
    {
      RDCERR("Failed ot map readback buffer memory");
    }
    else
    {
      // only write stencil to .y
      if(pass == 1)
      {
        pixel[1] = ((uint32_t *)pData)[0] / 255.0f;
      }
      else
      {
        pixel[0] = pData[0];
        pixel[1] = pData[1];
        pixel[2] = pData[2];
        pixel[3] = pData[3];
      }
    }

    vt->UnmapMemory(Unwrap(dev), m_PixelPick.ReadbackBuffer.UnwrappedMemory());
  }

  m_DebugWidth = oldW;
  m_DebugHeight = oldH;
}

bool VulkanReplay::GetMinMax(ResourceId texid, const Subresource &sub, CompType typeCast,
                             float *minval, float *maxval)
{
  const ImageInfo *imageInfo = NULL;
  {
    LockedConstImageStateRef state = m_pDriver->FindConstImageState(texid);
    if(!state)
      return false;
    imageInfo = &state->GetImageInfo();
  }

  if(IsDepthAndStencilFormat(imageInfo->format))
  {
    // for depth/stencil we need to run the code twice - once to fetch depth and once to fetch
    // stencil - since we can't process float depth and int stencil at the same time
    Vec4f depth[2] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    Vec4u stencil[2] = {{0, 0, 0, 0}, {1, 1, 1, 1}};

    bool success = GetMinMax(texid, sub, typeCast, false, &depth[0].x, &depth[1].x);

    if(!success)
      return false;

    success = GetMinMax(texid, sub, typeCast, true, (float *)&stencil[0].x, (float *)&stencil[1].x);

    if(!success)
      return false;

    // copy across into green channel, casting up to float, dividing by the range for this texture
    depth[0].y = float(stencil[0].x) / 255.0f;
    depth[1].y = float(stencil[1].x) / 255.0f;

    memcpy(minval, &depth[0], sizeof(depth[0]));
    memcpy(maxval, &depth[1], sizeof(depth[1]));

    return true;
  }

  return GetMinMax(texid, sub, typeCast, false, minval, maxval);
}

bool VulkanReplay::GetMinMax(ResourceId texid, const Subresource &sub, CompType typeCast,
                             bool stencil, float *minval, float *maxval)
{
  VkDevice dev = m_pDriver->GetDev();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  LockedConstImageStateRef state = m_pDriver->FindConstImageState(texid);
  if(!state)
    return false;
  bool isMemoryBound = state->isMemoryBound;
  VulkanCreationInfo::Image &iminfo = m_pDriver->m_CreationInfo.m_Image[texid];
  TextureDisplayViews &texviews = m_TexRender.TextureViews[texid];
  VkImage liveIm = m_pDriver->GetResourceManager()->GetHandle<VkImage>(texid);

  if(!isMemoryBound)
    return false;

  if(!IsStencilFormat(iminfo.format))
    stencil = false;

  CreateTexImageView(liveIm, iminfo, typeCast, texviews);

  VkImageView liveImView = texviews.views[0];

  // if it's not stencil-only and we're displaying stencil, use view 1
  if(texviews.castedFormat != VK_FORMAT_S8_UINT && stencil)
    liveImView = texviews.views[1];

  RDCASSERT(liveImView != VK_NULL_HANDLE);

  VkDescriptorImageInfo imdesc = {0};
  imdesc.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  imdesc.imageView = Unwrap(liveImView);
  imdesc.sampler = Unwrap(m_General.PointSampler);

  uint32_t descSetBinding = 0;
  uint32_t intTypeIndex = 0;

  if(IsUIntFormat(texviews.castedFormat))
  {
    descSetBinding = 10;
    intTypeIndex = 1;
  }
  else if(IsSIntFormat(texviews.castedFormat))
  {
    descSetBinding = 15;
    intTypeIndex = 2;
  }
  else
  {
    descSetBinding = 5;
  }

  int textype = 0;

  if(iminfo.type == VK_IMAGE_TYPE_1D)
  {
    textype = RESTYPE_TEX1D;
  }
  else if(iminfo.type == VK_IMAGE_TYPE_3D)
  {
    textype = RESTYPE_TEX3D;
  }
  else if(iminfo.type == VK_IMAGE_TYPE_2D)
  {
    textype = RESTYPE_TEX2D;
    if(iminfo.samples != VK_SAMPLE_COUNT_1_BIT)
      textype = RESTYPE_TEX2DMS;
  }

  if(stencil)
  {
    descSetBinding = 10;
    intTypeIndex = 1;
  }

  descSetBinding += textype;

  if(m_Histogram.m_MinMaxTilePipe[textype][intTypeIndex] == VK_NULL_HANDLE)
    return false;

  VkDescriptorBufferInfo bufdescs[3];
  RDCEraseEl(bufdescs);
  m_Histogram.m_MinMaxTileResult.FillDescriptor(bufdescs[0]);
  m_Histogram.m_MinMaxResult.FillDescriptor(bufdescs[1]);
  m_Histogram.m_HistogramUBO.FillDescriptor(bufdescs[2]);

  VkDescriptorImageInfo altimdesc[2] = {};
  for(uint32_t i = 1; i < GetYUVPlaneCount(texviews.castedFormat); i++)
  {
    RDCASSERT(texviews.views[i] != VK_NULL_HANDLE);
    altimdesc[i - 1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    altimdesc[i - 1].imageView = Unwrap(texviews.views[i]);
    altimdesc[i - 1].sampler = Unwrap(m_General.PointSampler);
  }

  VkWriteDescriptorSet writeSet[] = {

      // first pass on tiles
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
          0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[0],
          NULL    // destination = tile result
      },
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
          1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[0],
          NULL    // source = unused, bind tile result
      },
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]), 2,
       0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &bufdescs[2], NULL},

      // sampled view
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
       descSetBinding, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imdesc, NULL, NULL},
      // YUV secondary planes (if needed)
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]), 10,
       0, GetYUVPlaneCount(texviews.castedFormat) - 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       altimdesc, NULL, NULL},

      // second pass from tiles to result
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[1]),
          0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[1],
          NULL    // destination = result
      },
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[1]),
          1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[0],
          NULL    // source = tile result
      },
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[1]), 2,
       0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &bufdescs[2], NULL},
  };

  rdcarray<VkWriteDescriptorSet> writeSets;
  for(size_t i = 0; i < ARRAY_COUNT(writeSet); i++)
  {
    if(writeSet[i].descriptorCount > 0)
      writeSets.push_back(writeSet[i]);
  }

  for(size_t i = 0; i < ARRAY_COUNT(m_TexRender.DummyWrites); i++)
  {
    VkWriteDescriptorSet &write = m_TexRender.DummyWrites[i];

    // don't write dummy data in the actual slot
    if(write.dstBinding == descSetBinding)
      continue;

    // don't overwrite YUV texture slots if it's a YUV planar format
    if(write.dstBinding == 10)
    {
      if(write.dstArrayElement == 0 && GetYUVPlaneCount(texviews.castedFormat) >= 2)
        continue;
      if(write.dstArrayElement == 1 && GetYUVPlaneCount(texviews.castedFormat) >= 3)
        continue;
    }

    write.dstSet = Unwrap(m_Histogram.m_HistogramDescSet[0]);
    writeSets.push_back(write);
  }

  vt->UpdateDescriptorSets(Unwrap(dev), (uint32_t)writeSets.size(), &writeSets[0], 0, NULL);

  HistogramUBOData *data = (HistogramUBOData *)m_Histogram.m_HistogramUBO.Map(NULL);
  if(!data)
    return false;

  data->HistogramTextureResolution.x = (float)RDCMAX(uint32_t(iminfo.extent.width) >> sub.mip, 1U);
  data->HistogramTextureResolution.y = (float)RDCMAX(uint32_t(iminfo.extent.height) >> sub.mip, 1U);
  data->HistogramTextureResolution.z = (float)RDCMAX(uint32_t(iminfo.extent.depth) >> sub.mip, 1U);
  if(iminfo.type == VK_IMAGE_TYPE_3D)
    data->HistogramSlice =
        (float)RDCCLAMP(sub.slice, 0U, uint32_t(iminfo.extent.depth >> sub.mip) - 1) + 0.001f;
  else
    data->HistogramSlice = (float)RDCCLAMP(sub.slice, 0U, iminfo.arrayLayers - 1) + 0.001f;
  data->HistogramMip = (int)sub.mip;
  data->HistogramNumSamples = iminfo.samples;
  data->HistogramSample = (int)RDCCLAMP(sub.sample, 0U, uint32_t(iminfo.samples) - 1);
  if(sub.sample == ~0U)
    data->HistogramSample = -iminfo.samples;
  data->HistogramMin = 0.0f;
  data->HistogramMax = 1.0f;
  data->HistogramChannels = 0xf;

  Vec4u YUVDownsampleRate = {};
  Vec4u YUVAChannels = {};

  GetYUVShaderParameters(texviews.castedFormat, YUVDownsampleRate, YUVAChannels);

  data->HistogramYUVDownsampleRate = YUVDownsampleRate;
  data->HistogramYUVAChannels = YUVAChannels;

  m_Histogram.m_HistogramUBO.Unmap();

  VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

  VkCommandBuffer cmd = m_pDriver->GetNextCmd();

  if(cmd == VK_NULL_HANDLE)
    return false;

  vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);

  ImageBarrierSequence setupBarriers, cleanupBarriers;
  state->TempTransition(m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_SHADER_READ_BIT, setupBarriers, cleanupBarriers,
                        m_pDriver->GetImageTransitionInfo());
  m_pDriver->InlineSetupImageBarriers(cmd, setupBarriers);
  m_pDriver->SubmitAndFlushImageStateBarriers(setupBarriers);

  int blocksX = (int)ceil(iminfo.extent.width / float(HGRAM_PIXELS_PER_TILE * HGRAM_TILES_PER_BLOCK));
  int blocksY =
      (int)ceil(iminfo.extent.height / float(HGRAM_PIXELS_PER_TILE * HGRAM_TILES_PER_BLOCK));

  vt->CmdBindPipeline(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                      Unwrap(m_Histogram.m_MinMaxTilePipe[textype][intTypeIndex]));
  vt->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                            Unwrap(m_Histogram.m_HistogramPipeLayout), 0, 1,
                            UnwrapPtr(m_Histogram.m_HistogramDescSet[0]), 0, NULL);

  vt->CmdDispatch(Unwrap(cmd), blocksX, blocksY, 1);

  m_pDriver->InlineCleanupImageBarriers(cmd, cleanupBarriers);
  if(!cleanupBarriers.empty())
  {
    vt->EndCommandBuffer(Unwrap(cmd));
    m_pDriver->SubmitCmds();
    m_pDriver->FlushQ();
    m_pDriver->SubmitAndFlushImageStateBarriers(cleanupBarriers);
    cmd = m_pDriver->GetNextCmd();

    if(cmd == VK_NULL_HANDLE)
      return false;
    vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
  }

  VkBufferMemoryBarrier tilebarrier = {
      VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      NULL,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT,
      VK_QUEUE_FAMILY_IGNORED,
      VK_QUEUE_FAMILY_IGNORED,
      m_Histogram.m_MinMaxTileResult.UnwrappedBuffer(),
      0,
      m_Histogram.m_MinMaxTileResult.TotalSize(),
  };

  // ensure shader writes complete before coalescing the tiles
  DoPipelineBarrier(cmd, 1, &tilebarrier);

  vt->CmdBindPipeline(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                      Unwrap(m_Histogram.m_MinMaxResultPipe[intTypeIndex]));
  vt->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                            Unwrap(m_Histogram.m_HistogramPipeLayout), 0, 1,
                            UnwrapPtr(m_Histogram.m_HistogramDescSet[1]), 0, NULL);

  vt->CmdDispatch(Unwrap(cmd), 1, 1, 1);

  // ensure shader writes complete before copying back to readback buffer
  tilebarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  tilebarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  tilebarrier.buffer = m_Histogram.m_MinMaxResult.UnwrappedBuffer();
  tilebarrier.size = m_Histogram.m_MinMaxResult.TotalSize();

  DoPipelineBarrier(cmd, 1, &tilebarrier);

  VkBufferCopy bufcopy = {
      0,
      0,
      m_Histogram.m_MinMaxResult.TotalSize(),
  };

  vt->CmdCopyBuffer(Unwrap(cmd), m_Histogram.m_MinMaxResult.UnwrappedBuffer(),
                    m_Histogram.m_MinMaxReadback.UnwrappedBuffer(), 1, &bufcopy);

  // wait for copy to complete before mapping
  tilebarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  tilebarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  tilebarrier.buffer = m_Histogram.m_MinMaxReadback.UnwrappedBuffer();
  tilebarrier.size = m_Histogram.m_MinMaxResult.TotalSize();

  DoPipelineBarrier(cmd, 1, &tilebarrier);

  vt->EndCommandBuffer(Unwrap(cmd));

  // submit cmds and wait for idle so we can readback
  m_pDriver->SubmitCmds();
  m_pDriver->FlushQ();

  Vec4f *minmax = (Vec4f *)m_Histogram.m_MinMaxReadback.Map(NULL);
  if(!minmax)
    return false;

  minval[0] = minmax[0].x;
  minval[1] = minmax[0].y;
  minval[2] = minmax[0].z;
  minval[3] = minmax[0].w;

  maxval[0] = minmax[1].x;
  maxval[1] = minmax[1].y;
  maxval[2] = minmax[1].z;
  maxval[3] = minmax[1].w;

  m_Histogram.m_MinMaxReadback.Unmap();

  return true;
}

bool VulkanReplay::GetHistogram(ResourceId texid, const Subresource &sub, CompType typeCast,
                                float minval, float maxval, const rdcfixedarray<bool, 4> &channels,
                                rdcarray<uint32_t> &histogram)
{
  if(minval >= maxval)
    return false;

  VkDevice dev = m_pDriver->GetDev();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  LockedConstImageStateRef state = m_pDriver->FindConstImageState(texid);
  if(!state->isMemoryBound)
    return false;
  VulkanCreationInfo::Image &iminfo = m_pDriver->m_CreationInfo.m_Image[texid];
  TextureDisplayViews &texviews = m_TexRender.TextureViews[texid];
  VkImage liveIm = m_pDriver->GetResourceManager()->GetHandle<VkImage>(texid);

  bool stencil = false;
  // detect if stencil is selected
  if(IsStencilFormat(iminfo.format) && !channels[0] && channels[1] && !channels[2] && !channels[3])
    stencil = true;

  CreateTexImageView(liveIm, iminfo, typeCast, texviews);

  uint32_t descSetBinding = 0;
  uint32_t intTypeIndex = 0;

  if(IsUIntFormat(texviews.castedFormat))
  {
    descSetBinding = 10;
    intTypeIndex = 1;
  }
  else if(IsSIntFormat(texviews.castedFormat))
  {
    descSetBinding = 15;
    intTypeIndex = 2;
  }
  else
  {
    descSetBinding = 5;
  }

  int textype = 0;

  if(iminfo.type == VK_IMAGE_TYPE_1D)
  {
    textype = RESTYPE_TEX1D;
  }
  else if(iminfo.type == VK_IMAGE_TYPE_3D)
  {
    textype = RESTYPE_TEX3D;
  }
  else if(iminfo.type == VK_IMAGE_TYPE_2D)
  {
    textype = RESTYPE_TEX2D;
    if(iminfo.samples != VK_SAMPLE_COUNT_1_BIT)
      textype = RESTYPE_TEX2DMS;
  }

  if(stencil)
  {
    descSetBinding = 10;
    intTypeIndex = 1;

    // rescale the range so that stencil seems to fit to 0-1
    minval *= 255.0f;
    maxval *= 255.0f;
  }

  descSetBinding += textype;

  if(m_Histogram.m_HistogramPipe[textype][intTypeIndex] == VK_NULL_HANDLE)
  {
    histogram.resize(HGRAM_NUM_BUCKETS);
    for(size_t i = 0; i < HGRAM_NUM_BUCKETS; i++)
      histogram[i] = 1;
    return false;
  }

  VkImageView liveImView = texviews.views[0];

  // if it's not stencil-only and we're displaying stencil, use view 1
  if(stencil && texviews.castedFormat != VK_FORMAT_S8_UINT)
    liveImView = texviews.views[1];

  RDCASSERT(liveImView != VK_NULL_HANDLE);

  VkDescriptorImageInfo imdesc = {0};
  imdesc.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
  imdesc.imageView = Unwrap(liveImView);
  imdesc.sampler = Unwrap(m_General.PointSampler);

  VkDescriptorBufferInfo bufdescs[2];
  RDCEraseEl(bufdescs);
  m_Histogram.m_HistogramBuf.FillDescriptor(bufdescs[0]);
  m_Histogram.m_HistogramUBO.FillDescriptor(bufdescs[1]);

  VkDescriptorImageInfo altimdesc[2] = {};
  for(uint32_t i = 1; i < GetYUVPlaneCount(texviews.castedFormat); i++)
  {
    RDCASSERT(texviews.views[i] != VK_NULL_HANDLE);
    altimdesc[i - 1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    altimdesc[i - 1].imageView = Unwrap(texviews.views[i]);
    altimdesc[i - 1].sampler = Unwrap(m_General.PointSampler);
  }

  VkWriteDescriptorSet writeSet[] = {

      // histogram pass
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
          0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[0],
          NULL    // destination = histogram result
      },
      {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
          1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bufdescs[0],
          NULL    // source = unused, bind histogram result
      },
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]), 2,
       0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &bufdescs[1], NULL},
      // sampled view
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]),
       descSetBinding, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imdesc, NULL, NULL},
      // YUV secondary planes (if needed)
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, Unwrap(m_Histogram.m_HistogramDescSet[0]), 10,
       0, GetYUVPlaneCount(texviews.castedFormat) - 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       altimdesc, NULL, NULL},
  };

  rdcarray<VkWriteDescriptorSet> writeSets;
  for(size_t i = 0; i < ARRAY_COUNT(writeSet); i++)
  {
    if(writeSet[i].descriptorCount > 0)
      writeSets.push_back(writeSet[i]);
  }

  for(size_t i = 0; i < ARRAY_COUNT(m_TexRender.DummyWrites); i++)
  {
    VkWriteDescriptorSet &write = m_TexRender.DummyWrites[i];

    // don't write dummy data in the actual slot
    if(write.dstBinding == descSetBinding)
      continue;

    // don't overwrite YUV texture slots if it's a YUV planar format
    if(write.dstBinding == 10)
    {
      if(write.dstArrayElement == 0 && GetYUVPlaneCount(texviews.castedFormat) >= 2)
        continue;
      if(write.dstArrayElement == 1 && GetYUVPlaneCount(texviews.castedFormat) >= 3)
        continue;
    }

    write.dstSet = Unwrap(m_Histogram.m_HistogramDescSet[0]);
    writeSets.push_back(write);
  }

  vt->UpdateDescriptorSets(Unwrap(dev), (uint32_t)writeSets.size(), &writeSets[0], 0, NULL);

  HistogramUBOData *data = (HistogramUBOData *)m_Histogram.m_HistogramUBO.Map(NULL);
  if(!data)
    return false;

  data->HistogramTextureResolution.x = (float)RDCMAX(uint32_t(iminfo.extent.width) >> sub.mip, 1U);
  data->HistogramTextureResolution.y = (float)RDCMAX(uint32_t(iminfo.extent.height) >> sub.mip, 1U);
  data->HistogramTextureResolution.z = (float)RDCMAX(uint32_t(iminfo.extent.depth) >> sub.mip, 1U);
  if(iminfo.type == VK_IMAGE_TYPE_3D)
    data->HistogramSlice =
        (float)RDCCLAMP(sub.slice, 0U, uint32_t(iminfo.extent.depth >> sub.mip) - 1) + 0.001f;
  else
    data->HistogramSlice = (float)RDCCLAMP(sub.slice, 0U, iminfo.arrayLayers - 1) + 0.001f;
  data->HistogramMip = (int)sub.mip;
  data->HistogramNumSamples = iminfo.samples;
  data->HistogramSample = (int)RDCCLAMP(sub.sample, 0U, uint32_t(iminfo.samples) - 1);
  if(sub.sample == ~0U)
    data->HistogramSample = -iminfo.samples;
  data->HistogramMin = minval;

  // The calculation in the shader normalises each value between min and max, then multiplies by the
  // number of buckets.
  // But any value equal to HistogramMax must go into NUM_BUCKETS-1, so add a small delta.
  data->HistogramMax = maxval + maxval * 1e-6f;

  uint32_t chans = 0;
  if(channels[0])
    chans |= 0x1;
  if(channels[1])
    chans |= 0x2;
  if(channels[2])
    chans |= 0x4;
  if(channels[3])
    chans |= 0x8;

  // shuffle the channel selection, since stencil comes back in red
  if(stencil)
    chans = 0x1;

  data->HistogramChannels = chans;
  data->HistogramFlags = 0;

  Vec4u YUVDownsampleRate = {};
  Vec4u YUVAChannels = {};

  GetYUVShaderParameters(texviews.castedFormat, YUVDownsampleRate, YUVAChannels);

  data->HistogramYUVDownsampleRate = YUVDownsampleRate;
  data->HistogramYUVAChannels = YUVAChannels;

  m_Histogram.m_HistogramUBO.Unmap();

  VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

  VkCommandBuffer cmd = m_pDriver->GetNextCmd();

  if(cmd == VK_NULL_HANDLE)
    return false;

  vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);

  ImageBarrierSequence setupBarriers, cleanupBarriers;
  state->TempTransition(m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_GENERAL,
                        VK_ACCESS_SHADER_READ_BIT, setupBarriers, cleanupBarriers,
                        m_pDriver->GetImageTransitionInfo());
  m_pDriver->InlineSetupImageBarriers(cmd, setupBarriers);
  m_pDriver->SubmitAndFlushImageStateBarriers(setupBarriers);

  int blocksX = (int)ceil(iminfo.extent.width / float(HGRAM_PIXELS_PER_TILE * HGRAM_TILES_PER_BLOCK));
  int blocksY =
      (int)ceil(iminfo.extent.height / float(HGRAM_PIXELS_PER_TILE * HGRAM_TILES_PER_BLOCK));

  vt->CmdFillBuffer(Unwrap(cmd), m_Histogram.m_HistogramBuf.UnwrappedBuffer(), 0,
                    m_Histogram.m_HistogramBuf.TotalSize(), 0);

  vt->CmdBindPipeline(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                      Unwrap(m_Histogram.m_HistogramPipe[textype][intTypeIndex]));
  vt->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                            Unwrap(m_Histogram.m_HistogramPipeLayout), 0, 1,
                            UnwrapPtr(m_Histogram.m_HistogramDescSet[0]), 0, NULL);

  vt->CmdDispatch(Unwrap(cmd), blocksX, blocksY, 1);

  m_pDriver->InlineCleanupImageBarriers(cmd, cleanupBarriers);
  if(!cleanupBarriers.empty())
  {
    vt->EndCommandBuffer(Unwrap(cmd));
    m_pDriver->SubmitCmds();
    m_pDriver->FlushQ();
    m_pDriver->SubmitAndFlushImageStateBarriers(cleanupBarriers);
    cmd = m_pDriver->GetNextCmd();

    if(cmd == VK_NULL_HANDLE)
      return false;
    vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
  }

  VkBufferMemoryBarrier tilebarrier = {
      VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      NULL,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_TRANSFER_READ_BIT,
      VK_QUEUE_FAMILY_IGNORED,
      VK_QUEUE_FAMILY_IGNORED,
      m_Histogram.m_HistogramBuf.UnwrappedBuffer(),
      0,
      m_Histogram.m_HistogramBuf.TotalSize(),
  };

  // ensure shader writes complete before copying to readback buf
  DoPipelineBarrier(cmd, 1, &tilebarrier);

  VkBufferCopy bufcopy = {
      0,
      0,
      m_Histogram.m_HistogramBuf.TotalSize(),
  };

  vt->CmdCopyBuffer(Unwrap(cmd), m_Histogram.m_HistogramBuf.UnwrappedBuffer(),
                    m_Histogram.m_HistogramReadback.UnwrappedBuffer(), 1, &bufcopy);

  // wait for copy to complete before mapping
  tilebarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  tilebarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  tilebarrier.buffer = m_Histogram.m_HistogramReadback.UnwrappedBuffer();
  tilebarrier.size = m_Histogram.m_HistogramReadback.TotalSize();

  DoPipelineBarrier(cmd, 1, &tilebarrier);

  vt->EndCommandBuffer(Unwrap(cmd));

  // submit cmds and wait for idle so we can readback
  m_pDriver->SubmitCmds();
  m_pDriver->FlushQ();

  uint32_t *buckets = (uint32_t *)m_Histogram.m_HistogramReadback.Map(NULL);
  if(!buckets)
    return false;

  histogram.assign(buckets, HGRAM_NUM_BUCKETS);

  m_Histogram.m_HistogramReadback.Unmap();

  return true;
}

rdcarray<EventUsage> VulkanReplay::GetUsage(ResourceId id)
{
  if(m_pDriver->m_CreationInfo.m_Image.find(id) == m_pDriver->m_CreationInfo.m_Image.end() &&
     m_pDriver->m_CreationInfo.m_Buffer.find(id) == m_pDriver->m_CreationInfo.m_Buffer.end())
  {
    return {EventUsage(0, ResourceUsage::Unused)};
  }

  return m_pDriver->GetUsage(id);
}

void VulkanReplay::CopyPixelForPixelHistory(VkCommandBuffer cmd, VkOffset2D offset, uint32_t sample,
                                            uint32_t bufferOffset, VkFormat format,
                                            VkDescriptorSet descSet)
{
  VkPipeline pipe;
  if(IsDepthOrStencilFormat(format))
    pipe = m_PixelHistory.MSCopyDepthPipe;
  else
    pipe = m_PixelHistory.MSCopyPipe;
  if(pipe == VK_NULL_HANDLE)
    return;
  if(!m_pDriver->GetDeviceEnabledFeatures().shaderStorageImageWriteWithoutFormat)
    return;

  ObjDisp(cmd)->CmdBindPipeline(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE, Unwrap(pipe));

  int32_t params[8] = {(int32_t)sample,
                       offset.x,
                       offset.y,
                       (int32_t)bufferOffset,
                       !IsStencilOnlyFormat(format),
                       IsStencilFormat(format),
                       0,
                       0};
  ObjDisp(cmd)->CmdBindDescriptorSets(Unwrap(cmd), VK_PIPELINE_BIND_POINT_COMPUTE,
                                      Unwrap(m_PixelHistory.MSCopyPipeLayout), 0, 1,
                                      UnwrapPtr(descSet), 0, NULL);

  ObjDisp(cmd)->CmdPushConstants(Unwrap(cmd), Unwrap(m_PixelHistory.MSCopyPipeLayout),
                                 VK_SHADER_STAGE_ALL, 0, 8 * 4, params);
  ObjDisp(cmd)->CmdDispatch(Unwrap(cmd), 1, 1, 1);
}

void VulkanReplay::GetTextureData(ResourceId tex, const Subresource &sub,
                                  const GetTextureDataParams &params, bytebuf &data)
{
  bool wasms = false;
  bool resolve = params.resolve;
  bool copyToBuffer = true;

  if(m_pDriver->m_CreationInfo.m_Image.find(tex) == m_pDriver->m_CreationInfo.m_Image.end())
  {
    RDCERR("Trying to get texture data for unknown ID %s!", ToStr(tex).c_str());
    return;
  }

  const VulkanCreationInfo::Image &imInfo = m_pDriver->m_CreationInfo.m_Image[tex];

  LockedConstImageStateRef lockedImage = m_pDriver->FindConstImageState(tex);
  if(!lockedImage || !lockedImage->isMemoryBound)
    return;
  const ImageState *srcImageState = &*lockedImage;
  ImageState tmpImageState;

  VkMarkerRegion region(StringFormat::Fmt("GetTextureData(%u, %u, %u, remap=%d)", sub.mip,
                                          sub.slice, sub.sample, params.remap));

  Subresource s = sub;

  s.slice = RDCMIN(uint32_t(imInfo.arrayLayers - 1), s.slice);
  s.sample = RDCMIN(uint32_t(imInfo.samples - 1), s.sample);
  s.mip = RDCMIN(uint32_t(imInfo.mipLevels - 1), s.mip);

  VkImageCreateInfo imCreateInfo = {
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      NULL,
      0,
      imInfo.type,
      imInfo.format,
      imInfo.extent,
      imInfo.mipLevels,
      imInfo.arrayLayers,
      imInfo.samples,
      VK_IMAGE_TILING_OPTIMAL,
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      VK_SHARING_MODE_EXCLUSIVE,
      0,
      NULL,
      VK_IMAGE_LAYOUT_UNDEFINED,
  };

  VkImageAspectFlags imageAspects = FormatImageAspects(imInfo.format);
  bool isDepth = (imageAspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  bool isStencil = (imageAspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
  bool isPlanar = (imageAspects & VK_IMAGE_ASPECT_PLANE_0_BIT) != 0;
  uint32_t planeCount = GetYUVPlaneCount(imInfo.format);

  VkImage liveWrappedImage = GetResourceManager()->GetHandle<VkImage>(tex);

  VkImage srcImage = Unwrap(liveWrappedImage);
  VkImage tmpImage = VK_NULL_HANDLE;
  VkImage wrappedTmpImage = VK_NULL_HANDLE;
  VkDeviceMemory tmpMemory = VK_NULL_HANDLE;

  VkFramebuffer *tmpFB = NULL;
  VkImageView *tmpView = NULL;
  uint32_t numFBs = 0;
  VkRenderPass tmpRP = VK_NULL_HANDLE;
  VkRenderPass tmpRPStencil = VK_NULL_HANDLE;

  VkDevice dev = m_pDriver->GetDev();
  VkCommandBuffer cmd = m_pDriver->GetNextCmd();
  const VkDevDispatchTable *vt = ObjDisp(dev);

  if(cmd == VK_NULL_HANDLE)
    return;

  VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

  VkResult vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
  CHECK_VKR(m_pDriver, vkr);

  size_t dataSize = 0;
  VkBuffer readbackBuf = VK_NULL_HANDLE;
  VkDeviceMemory readbackMem = VK_NULL_HANDLE;

  if(imInfo.samples > 1)
  {
    // make image n-array instead of n-samples
    imCreateInfo.arrayLayers *= imCreateInfo.samples;
    imCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;

    wasms = true;
  }

  if(wasms && (isDepth || isStencil))
    resolve = false;

  if(params.remap != RemapTexture::NoRemap)
  {
    int renderFlags = 0;

    // force readback texture to RGBA8 unorm
    if(params.remap == RemapTexture::RGBA8)
    {
      if(IsSRGBFormat(imCreateInfo.format))
      {
        imCreateInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        renderFlags |= eTexDisplay_RemapSRGB;
      }
      else
      {
        imCreateInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
      }
    }
    else if(params.remap == RemapTexture::RGBA16)
    {
      imCreateInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      renderFlags = eTexDisplay_16Render;
    }
    else if(params.remap == RemapTexture::RGBA32)
    {
      imCreateInfo.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      renderFlags = eTexDisplay_32Render;
    }
    else
    {
      RDCERR("Unsupported remap format: %u", params.remap);
    }

    imCreateInfo.format = GetViewCastedFormat(imCreateInfo.format, BaseRemapType(params));

    if(IsUIntFormat(imCreateInfo.format))
      renderFlags |= eTexDisplay_RemapUInt;
    else if(IsSIntFormat(imCreateInfo.format))
      renderFlags |= eTexDisplay_RemapSInt;
    else
      renderFlags |= eTexDisplay_RemapFloat;

    // force to 1 array slice, 1 mip
    imCreateInfo.arrayLayers = 1;
    imCreateInfo.mipLevels = 1;
    // force to 2D
    imCreateInfo.imageType = VK_IMAGE_TYPE_2D;
    imCreateInfo.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    // we'll need to cast to remap the stencil part
    if(IsStencilFormat(imInfo.format))
      imCreateInfo.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;

    imCreateInfo.extent.width = RDCMAX(1U, imCreateInfo.extent.width >> s.mip);
    imCreateInfo.extent.height = RDCMAX(1U, imCreateInfo.extent.height >> s.mip);
    imCreateInfo.extent.depth = RDCMAX(1U, imCreateInfo.extent.depth >> s.mip);

    // convert a 3D texture into a 2D array, so we can render to the slices without needing
    // KHR_maintenance1
    if(imCreateInfo.extent.depth > 1)
    {
      imCreateInfo.arrayLayers = imCreateInfo.extent.depth;
      imCreateInfo.extent.depth = 1;
    }

    // create render texture similar to readback texture
    vt->CreateImage(Unwrap(dev), &imCreateInfo, NULL, &tmpImage);
    wrappedTmpImage = tmpImage;
    GetResourceManager()->WrapResource(ResourceId(), Unwrap(dev), wrappedTmpImage);
    tmpImageState = ImageState(wrappedTmpImage, ImageInfo(imCreateInfo), eFrameRef_None);

    NameVulkanObject(wrappedTmpImage, "GetTextureData tmpImage");

    VkMemoryRequirements mrq = {0};
    vt->GetImageMemoryRequirements(Unwrap(dev), tmpImage, &mrq);

    VkMemoryAllocateInfo allocInfo = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        NULL,
        mrq.size,
        m_pDriver->GetGPULocalMemoryIndex(mrq.memoryTypeBits),
    };

    vkr = vt->AllocateMemory(Unwrap(dev), &allocInfo, NULL, &tmpMemory);
    CHECK_VKR(m_pDriver, vkr);

    if(vkr != VK_SUCCESS)
      return;

    vkr = vt->BindImageMemory(Unwrap(dev), tmpImage, tmpMemory, 0);
    CHECK_VKR(m_pDriver, vkr);

    tmpImageState.InlineTransition(
        cmd, m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, m_pDriver->GetImageTransitionInfo());

    // end this command buffer, the rendertexture below will use its own and we want to ensure
    // ordering
    vt->EndCommandBuffer(Unwrap(cmd));

    if(Vulkan_Debug_SingleSubmitFlushing())
      m_pDriver->SubmitCmds();

    // create framebuffer/render pass to render to
    VkAttachmentDescription attDesc = {0,
                                       imCreateInfo.format,
                                       VK_SAMPLE_COUNT_1_BIT,
                                       VK_ATTACHMENT_LOAD_OP_LOAD,
                                       VK_ATTACHMENT_STORE_OP_STORE,
                                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkAttachmentReference attRef = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass = {
        0,    VK_PIPELINE_BIND_POINT_GRAPHICS,
        0,    NULL,       // inputs
        1,    &attRef,    // color
        NULL,             // resolve
        NULL,             // depth-stencil
        0,    NULL,       // preserve
    };

    VkRenderPassCreateInfo rpinfo = {
        VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        NULL,
        0,
        1,
        &attDesc,
        1,
        &subpass,
        0,
        NULL,    // dependencies
    };
    vt->CreateRenderPass(Unwrap(dev), &rpinfo, NULL, &tmpRP);

    numFBs = imCreateInfo.arrayLayers;

    // we'll need twice as many temp views/FBs for stencil views
    if(IsStencilFormat(imInfo.format))
    {
      tmpFB = new VkFramebuffer[numFBs * 2];
      tmpView = new VkImageView[numFBs * 2];
    }
    else
    {
      tmpFB = new VkFramebuffer[numFBs];
      tmpView = new VkImageView[numFBs];
    }

    int oldW = m_DebugWidth, oldH = m_DebugHeight;

    m_DebugWidth = imCreateInfo.extent.width;
    m_DebugHeight = imCreateInfo.extent.height;

    int renderCount = 0;

    // if 3d texture, render each slice separately, otherwise render once
    for(uint32_t i = 0; i < numFBs; i++)
    {
      if(numFBs > 1 && (renderCount % m_TexRender.UBO.GetRingCount()) == 0)
      {
        m_pDriver->SubmitCmds();
        m_pDriver->FlushQ();
      }

      TextureDisplay texDisplay;

      texDisplay.red = texDisplay.green = texDisplay.blue = texDisplay.alpha = true;
      texDisplay.hdrMultiplier = -1.0f;
      texDisplay.linearDisplayAsGamma = false;
      texDisplay.overlay = DebugOverlay::NoOverlay;
      texDisplay.flipY = false;
      texDisplay.subresource.mip = s.mip;
      texDisplay.subresource.slice = imInfo.type == VK_IMAGE_TYPE_3D ? i : s.slice;
      texDisplay.subresource.sample =
          imInfo.type == VK_IMAGE_TYPE_3D ? 0 : (resolve ? ~0U : s.sample);
      texDisplay.customShaderId = ResourceId();
      texDisplay.rangeMin = params.blackPoint;
      texDisplay.rangeMax = params.whitePoint;
      texDisplay.scale = 1.0f;
      texDisplay.resourceId = tex;
      texDisplay.typeCast = params.typeCast;
      texDisplay.rawOutput = false;
      texDisplay.xOffset = 0;
      texDisplay.yOffset = 0;

      VkImageViewCreateInfo viewInfo = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          NULL,
          m_pDriver->DefaultImageViewCreateFlags(),
          tmpImage,
          VK_IMAGE_VIEW_TYPE_2D,
          imCreateInfo.format,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {
              VK_IMAGE_ASPECT_COLOR_BIT,
              0,
              VK_REMAINING_MIP_LEVELS,
              i,
              1,
          },
      };

      vkr = vt->CreateImageView(Unwrap(dev), &viewInfo, NULL, &tmpView[i]);
      CHECK_VKR(m_pDriver, vkr);

      NameUnwrappedVulkanObject(tmpView[i], "GetTextureData tmpView[i]");

      VkFramebufferCreateInfo fbinfo = {
          VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
          NULL,
          0,
          tmpRP,
          1,
          &tmpView[i],
          (uint32_t)imCreateInfo.extent.width,
          (uint32_t)imCreateInfo.extent.height,
          1,
      };

      vkr = vt->CreateFramebuffer(Unwrap(dev), &fbinfo, NULL, &tmpFB[i]);
      CHECK_VKR(m_pDriver, vkr);

      VkClearValue clearval = {};
      VkRenderPassBeginInfo rpbegin = {
          VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
          NULL,
          tmpRP,
          tmpFB[i],
          {{
               0,
               0,
           },
           {imCreateInfo.extent.width, imCreateInfo.extent.height}},
          1,
          &clearval,
      };

      RenderTextureInternal(texDisplay, *srcImageState, rpbegin, renderFlags);
      renderCount++;

      // for textures with stencil, do another draw to copy the stencil
      if(isStencil)
      {
        viewInfo.format = GetViewCastedFormat(viewInfo.format, CompType::UInt);

        attDesc.format = viewInfo.format;
        vkr = vt->CreateRenderPass(Unwrap(dev), &rpinfo, NULL, &tmpRPStencil);
        CHECK_VKR(m_pDriver, vkr);
        fbinfo.renderPass = tmpRPStencil;
        rpbegin.renderPass = tmpRPStencil;

        vkr = vt->CreateImageView(Unwrap(dev), &viewInfo, NULL, &tmpView[i + numFBs]);
        CHECK_VKR(m_pDriver, vkr);
        NameUnwrappedVulkanObject(tmpView[i + numFBs], "GetTextureData tmpView[i]");
        fbinfo.pAttachments = &tmpView[i + numFBs];
        vkr = vt->CreateFramebuffer(Unwrap(dev), &fbinfo, NULL, &tmpFB[i + numFBs]);
        CHECK_VKR(m_pDriver, vkr);
        rpbegin.framebuffer = tmpFB[i + numFBs];

        int stencilFlags = renderFlags;
        stencilFlags &= ~eTexDisplay_RemapFloat;
        stencilFlags &= ~eTexDisplay_RemapSRGB;
        stencilFlags |= eTexDisplay_RemapUInt | eTexDisplay_GreenOnly;

        texDisplay.red = texDisplay.blue = texDisplay.alpha = false;

        // S8 renders into red
        if(IsStencilOnlyFormat(imInfo.format))
        {
          texDisplay.red = true;
          texDisplay.green = false;
          stencilFlags &= ~eTexDisplay_GreenOnly;
        }

        RenderTextureInternal(texDisplay, *srcImageState, rpbegin, stencilFlags);
        renderCount++;
      }
    }

    m_DebugWidth = oldW;
    m_DebugHeight = oldH;

    srcImage = tmpImage;
    srcImageState = &tmpImageState;

    // fetch a new command buffer for copy & readback
    cmd = m_pDriver->GetNextCmd();

    if(cmd == VK_NULL_HANDLE)
      return;

    vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
    CHECK_VKR(m_pDriver, vkr);

    tmpImageState.InlineTransition(cmd, m_pDriver->m_QueueFamilyIdx,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT, m_pDriver->GetImageTransitionInfo());

    // these have already been selected, don't need to fetch that subresource
    // when copying back to readback buffer
    s.slice = 0;
    s.mip = 0;

    // no longer depth, if it was
    isDepth = false;
    isStencil = false;
    isPlanar = false;
  }
  else if(wasms && resolve)
  {
    // force to 1 array slice, 1 mip
    imCreateInfo.arrayLayers = 1;
    imCreateInfo.mipLevels = 1;

    imCreateInfo.extent.width = RDCMAX(1U, imCreateInfo.extent.width >> s.mip);
    imCreateInfo.extent.height = RDCMAX(1U, imCreateInfo.extent.height >> s.mip);

    // create resolve texture
    vt->CreateImage(Unwrap(dev), &imCreateInfo, NULL, &tmpImage);
    wrappedTmpImage = tmpImage;
    GetResourceManager()->WrapResource(ResourceId(), Unwrap(dev), wrappedTmpImage);
    tmpImageState = ImageState(wrappedTmpImage, ImageInfo(imCreateInfo), eFrameRef_None);

    NameVulkanObject(wrappedTmpImage, "GetTextureData tmpImage");

    VkMemoryRequirements mrq = {0};
    vt->GetImageMemoryRequirements(Unwrap(dev), tmpImage, &mrq);

    VkMemoryAllocateInfo allocInfo = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        NULL,
        mrq.size,
        m_pDriver->GetGPULocalMemoryIndex(mrq.memoryTypeBits),
    };

    vkr = vt->AllocateMemory(Unwrap(dev), &allocInfo, NULL, &tmpMemory);
    CHECK_VKR(m_pDriver, vkr);

    if(vkr != VK_SUCCESS)
      return;

    vkr = vt->BindImageMemory(Unwrap(dev), tmpImage, tmpMemory, 0);
    CHECK_VKR(m_pDriver, vkr);

    RDCASSERT(!isDepth && !isStencil);

    VkImageResolve resolveRegion = {
        {VK_IMAGE_ASPECT_COLOR_BIT, s.mip, s.slice, 1},
        {0, 0, 0},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        {0, 0, 0},
        imCreateInfo.extent,
    };

    tmpImageState.InlineTransition(
        cmd, m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
        VK_ACCESS_TRANSFER_WRITE_BIT, m_pDriver->GetImageTransitionInfo());
    ImageBarrierSequence setupBarriers, cleanupBarriers;
    srcImageState->TempTransition(m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  VK_ACCESS_TRANSFER_READ_BIT, setupBarriers, cleanupBarriers,
                                  m_pDriver->GetImageTransitionInfo());
    m_pDriver->InlineSetupImageBarriers(cmd, setupBarriers);
    m_pDriver->SubmitAndFlushImageStateBarriers(setupBarriers);

    // resolve from live texture to resolve texture
    vt->CmdResolveImage(Unwrap(cmd), srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmpImage,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &resolveRegion);

    tmpImageState.InlineTransition(cmd, m_pDriver->m_QueueFamilyIdx,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT, m_pDriver->GetImageTransitionInfo());

    m_pDriver->InlineCleanupImageBarriers(cmd, cleanupBarriers);

    if(!cleanupBarriers.empty())
    {
      // ensure this resolve happens before handing back the source image to the original queue
      vkr = vt->EndCommandBuffer(Unwrap(cmd));
      CHECK_VKR(m_pDriver, vkr);

      m_pDriver->SubmitCmds();
      m_pDriver->FlushQ();

      m_pDriver->SubmitAndFlushImageStateBarriers(cleanupBarriers);

      // fetch a new command buffer for remaining work
      cmd = m_pDriver->GetNextCmd();

      if(cmd == VK_NULL_HANDLE)
        return;

      vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
      CHECK_VKR(m_pDriver, vkr);
    }
    srcImageState = &tmpImageState;

    srcImage = tmpImage;

    // these have already been selected, don't need to fetch that subresource
    // when copying back to readback buffer
    s.slice = 0;
    s.mip = 0;
  }
  else if(wasms)
  {
    dataSize = (size_t)GetByteSize(imInfo.extent.width, imInfo.extent.height, imInfo.extent.depth,
                                   imCreateInfo.format, s.mip);

    // buffer size needs to be align to the int for shader writing
    VkBufferCreateInfo bufInfo = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        NULL,
        0,
        AlignUp(dataSize, (size_t)4U),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };

    vkr = vt->CreateBuffer(Unwrap(dev), &bufInfo, NULL, &readbackBuf);
    CHECK_VKR(m_pDriver, vkr);

    VkMemoryRequirements mrq = {0};

    vt->GetBufferMemoryRequirements(Unwrap(dev), readbackBuf, &mrq);

    VkMemoryAllocateInfo allocInfo = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        NULL,
        mrq.size,
        m_pDriver->GetReadbackMemoryIndex(mrq.memoryTypeBits),
    };
    vkr = vt->AllocateMemory(Unwrap(dev), &allocInfo, NULL, &readbackMem);
    CHECK_VKR(m_pDriver, vkr);

    if(vkr != VK_SUCCESS)
      return;

    vkr = vt->BindBufferMemory(Unwrap(dev), readbackBuf, readbackMem, 0);
    CHECK_VKR(m_pDriver, vkr);

    // copy/expand multisampled live texture to readback buffer
    ImageBarrierSequence setupBarriers, cleanupBarriers;
    srcImageState->TempTransition(m_pDriver->m_QueueFamilyIdx,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_ACCESS_SHADER_READ_BIT, setupBarriers, cleanupBarriers,
                                  m_pDriver->GetImageTransitionInfo());
    m_pDriver->InlineSetupImageBarriers(cmd, setupBarriers);
    m_pDriver->SubmitAndFlushImageStateBarriers(setupBarriers);

    GetDebugManager()->CopyTex2DMSToBuffer(cmd, readbackBuf, srcImage, imCreateInfo.extent, s.slice,
                                           1, s.sample, 1, imCreateInfo.format);

    m_pDriver->InlineCleanupImageBarriers(cmd, cleanupBarriers);

    if(!cleanupBarriers.empty())
    {
      // ensure this resolve happens before handing back the source image to the original queue
      vkr = vt->EndCommandBuffer(Unwrap(cmd));
      CHECK_VKR(m_pDriver, vkr);

      m_pDriver->SubmitCmds();
      m_pDriver->FlushQ();

      m_pDriver->SubmitAndFlushImageStateBarriers(cleanupBarriers);

      // fetch a new command buffer for remaining work
      cmd = m_pDriver->GetNextCmd();

      if(cmd == VK_NULL_HANDLE)
        return;

      vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
      CHECK_VKR(m_pDriver, vkr);
    }

    // readback buffer has already been populated, no need to call CmdCopyImageToBuffer
    copyToBuffer = false;
  }

  VkDeviceSize stencilOffset = 0;
  // if we have no tmpImage, we're copying directly from the real image
  if(copyToBuffer)
  {
    ImageBarrierSequence cleanupBarriers;
    if(tmpImage == VK_NULL_HANDLE)
    {
      ImageBarrierSequence setupBarriers;
      srcImageState->TempTransition(m_pDriver->m_QueueFamilyIdx, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_ACCESS_TRANSFER_READ_BIT, setupBarriers, cleanupBarriers,
                                    m_pDriver->GetImageTransitionInfo());
      m_pDriver->InlineSetupImageBarriers(cmd, setupBarriers);
      m_pDriver->SubmitAndFlushImageStateBarriers(setupBarriers);
    }

    rdcarray<VkBufferImageCopy> copyregions;

    VkBufferImageCopy copyRegionTemplate = {
        0,
        0,
        0,
        {VK_IMAGE_ASPECT_NONE, s.mip, s.slice, 1},
        {
            0,
            0,
            0,
        },
        {RDCMAX(1U, imCreateInfo.extent.width >> s.mip),
         RDCMAX(1U, imCreateInfo.extent.height >> s.mip),
         RDCMAX(1U, imCreateInfo.extent.depth >> s.mip)},
    };

    if(isDepth || isStencil)
    {
      if(isDepth)
      {
        copyRegionTemplate.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        copyregions.push_back(copyRegionTemplate);

        // Stencil offset (if present)
        copyRegionTemplate.bufferOffset = stencilOffset =
            GetByteSize(imInfo.extent.width, imInfo.extent.height, imInfo.extent.depth,
                        GetDepthOnlyFormat(imCreateInfo.format), s.mip);
        copyRegionTemplate.bufferOffset = AlignUp(copyRegionTemplate.bufferOffset, (VkDeviceSize)4);
      }

      if(isStencil)
      {
        copyRegionTemplate.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
        copyregions.push_back(copyRegionTemplate);
      }
    }
    else if(isPlanar)
    {
      for(uint32_t i = 0; i < planeCount; i++)
      {
        copyRegionTemplate.imageSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT << i;

        VkExtent2D planeExtent =
            GetPlaneShape(RDCMAX(1U, imCreateInfo.extent.width >> s.mip),
                          RDCMAX(1U, imCreateInfo.extent.height >> s.mip), imCreateInfo.format, i);
        copyRegionTemplate.imageExtent.width = planeExtent.width;
        copyRegionTemplate.imageExtent.height = planeExtent.height;

        copyregions.push_back(copyRegionTemplate);

        copyRegionTemplate.bufferOffset +=
            GetPlaneByteSize(imCreateInfo.extent.width, imCreateInfo.extent.height,
                             imCreateInfo.extent.depth, imCreateInfo.format, s.mip, i);
      }
    }
    else
    {
      copyRegionTemplate.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      copyregions.push_back(copyRegionTemplate);
    }

    dataSize = (size_t)GetByteSize(imInfo.extent.width, imInfo.extent.height, imInfo.extent.depth,
                                   imCreateInfo.format, s.mip);

    if(imCreateInfo.format == VK_FORMAT_D24_UNORM_S8_UINT)
    {
      // for most combined depth-stencil images this will be large enough for both to be copied
      // separately, but for D24S8 we need to add extra space since they won't be copied packed
      dataSize = AlignUp(dataSize, (size_t)4U);
      dataSize += (size_t)GetByteSize(imInfo.extent.width, imInfo.extent.height,
                                      imInfo.extent.depth, VK_FORMAT_S8_UINT, s.mip);
    }

    VkBufferCreateInfo bufInfo = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        NULL,
        0,
        dataSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };

    vkr = vt->CreateBuffer(Unwrap(dev), &bufInfo, NULL, &readbackBuf);
    CHECK_VKR(m_pDriver, vkr);

    VkMemoryRequirements mrq = {0};

    vt->GetBufferMemoryRequirements(Unwrap(dev), readbackBuf, &mrq);

    VkMemoryAllocateInfo allocInfo = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        NULL,
        mrq.size,
        m_pDriver->GetReadbackMemoryIndex(mrq.memoryTypeBits),
    };
    vkr = vt->AllocateMemory(Unwrap(dev), &allocInfo, NULL, &readbackMem);
    CHECK_VKR(m_pDriver, vkr);

    if(vkr != VK_SUCCESS)
      return;

    vkr = vt->BindBufferMemory(Unwrap(dev), readbackBuf, readbackMem, 0);
    CHECK_VKR(m_pDriver, vkr);

    if(imInfo.type == VK_IMAGE_TYPE_3D && params.remap != RemapTexture::NoRemap)
    {
      // copy in each slice from the 2D array we created to render out the 3D texture
      for(uint32_t i = 0; i < imCreateInfo.arrayLayers; i++)
      {
        copyregions[0].imageSubresource.baseArrayLayer = i;
        copyregions[0].bufferOffset =
            i * GetByteSize(imCreateInfo.extent.width, imCreateInfo.extent.height, 1,
                            imCreateInfo.format, s.mip);
        vt->CmdCopyImageToBuffer(Unwrap(cmd), srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 readbackBuf, (uint32_t)copyregions.size(), copyregions.data());
      }
    }
    else
    {
      if(imInfo.type == VK_IMAGE_TYPE_3D)
        copyregions[0].imageSubresource.baseArrayLayer = 0;

      // copy from desired subresource in srcImage to buffer
      vt->CmdCopyImageToBuffer(Unwrap(cmd), srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readbackBuf, (uint32_t)copyregions.size(), copyregions.data());
    }

    // if we have no tmpImage, we're copying directly from the real image
    if(tmpImage == VK_NULL_HANDLE)
    {
      m_pDriver->InlineCleanupImageBarriers(cmd, cleanupBarriers);

      if(!cleanupBarriers.empty())
      {
        // ensure this resolve happens before handing back the source image to the original queue
        vkr = vt->EndCommandBuffer(Unwrap(cmd));
        CHECK_VKR(m_pDriver, vkr);

        m_pDriver->SubmitCmds();
        m_pDriver->FlushQ();

        m_pDriver->SubmitAndFlushImageStateBarriers(cleanupBarriers);

        // fetch a new command buffer for remaining work
        cmd = m_pDriver->GetNextCmd();

        if(cmd == VK_NULL_HANDLE)
          return;

        vkr = vt->BeginCommandBuffer(Unwrap(cmd), &beginInfo);
        CHECK_VKR(m_pDriver, vkr);
      }
    }
  }

  VkBufferMemoryBarrier bufBarrier = {
      VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      NULL,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_HOST_READ_BIT,
      VK_QUEUE_FAMILY_IGNORED,
      VK_QUEUE_FAMILY_IGNORED,
      readbackBuf,
      0,
      dataSize,
  };

  // wait for copy to finish before reading back to host
  DoPipelineBarrier(cmd, 1, &bufBarrier);

  vt->EndCommandBuffer(Unwrap(cmd));

  m_pDriver->SubmitCmds();
  m_pDriver->FlushQ();

  // map the buffer and copy to return buffer
  byte *pData = NULL;
  vkr = vt->MapMemory(Unwrap(dev), readbackMem, 0, VK_WHOLE_SIZE, 0, (void **)&pData);
  CHECK_VKR(m_pDriver, vkr);
  if(vkr != VK_SUCCESS)
    return;
  if(!pData)
  {
    RDCERR("Manually reporting failed memory map");
    CHECK_VKR(m_pDriver, VK_ERROR_MEMORY_MAP_FAILED);
    return;
  }

  VkMappedMemoryRange range = {
      VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, readbackMem, 0, VK_WHOLE_SIZE,
  };

  vkr = vt->InvalidateMappedMemoryRanges(Unwrap(dev), 1, &range);
  CHECK_VKR(m_pDriver, vkr);

  RDCASSERT(pData != NULL);

  data.resize(dataSize);

  if(params.remap == RemapTexture::RGBA32 && IsDepthAndStencilFormat(imInfo.format))
  {
    memcpy(data.data(), pData, dataSize);

    Vec4f *output = (Vec4f *)data.data();
    Vec4u *input = (Vec4u *)pData;
    for(size_t i = 0; i < dataSize / sizeof(Vec4u); i++)
      output[i].y = float(input[i].y) / 255.0f;
  }
  else if(isDepth && isStencil && copyToBuffer)
  {
    // We only need to manually interleave if we use CmdCopyImageToBuffer.
    // CopyDepthTex2DMS2Buffer will produce interleaved results.
    size_t pixelCount = std::max(1U, imCreateInfo.extent.width >> s.mip) *
                        std::max(1U, imCreateInfo.extent.height >> s.mip) *
                        std::max(1U, imCreateInfo.extent.depth >> s.mip);

    // for some reason reading direct from mapped memory here is *super* slow on android (1.5s to
    // iterate over the image), so we memcpy to a temporary buffer.
    rdcarray<byte> tmp;
    tmp.resize((size_t)stencilOffset + pixelCount * sizeof(uint8_t));
    memcpy(tmp.data(), pData, tmp.size());

    if(imCreateInfo.format == VK_FORMAT_D16_UNORM_S8_UINT)
    {
      uint16_t *dSrc = (uint16_t *)tmp.data();
      uint8_t *sSrc = (uint8_t *)(tmp.data() + stencilOffset);

      uint16_t *dDst = (uint16_t *)data.data();
      uint16_t *sDst = dDst + 1;    // interleaved, next pixel

      for(size_t i = 0; i < pixelCount; i++)
      {
        *dDst = *dSrc;
        *sDst = *sSrc;

        // increment source pointers by 1 since they're separate, and dest pointers by 2 since
        // they're interleaved
        dDst += 2;
        sDst += 2;

        sSrc++;
        dSrc++;
      }
    }
    else if(imCreateInfo.format == VK_FORMAT_D24_UNORM_S8_UINT)
    {
      // we can copy the depth from D24 as a 32-bit integer, since the remaining bits are garbage
      // and we overwrite them with stencil
      uint32_t *dSrc = (uint32_t *)tmp.data();
      uint8_t *sSrc = (uint8_t *)(tmp.data() + stencilOffset);

      uint32_t *dst = (uint32_t *)data.data();

      for(size_t i = 0; i < pixelCount; i++)
      {
        // pack the data together again, stencil in top bits
        *dst = (*dSrc & 0x00ffffff) | (uint32_t(*sSrc) << 24);

        dst++;
        sSrc++;
        dSrc++;
      }
    }
    else
    {
      uint32_t *dSrc = (uint32_t *)tmp.data();
      uint8_t *sSrc = (uint8_t *)(tmp.data() + stencilOffset);

      uint32_t *dDst = (uint32_t *)data.data();
      uint32_t *sDst = dDst + 1;    // interleaved, next pixel

      for(size_t i = 0; i < pixelCount; i++)
      {
        *dDst = *dSrc;
        *sDst = *sSrc;

        // increment source pointers by 1 since they're separate, and dest pointers by 2 since
        // they're interleaved
        dDst += 2;
        sDst += 2;

        sSrc++;
        dSrc++;
      }
    }
    // need to manually copy to interleave pixels
  }
  else
  {
    memcpy(data.data(), pData, dataSize);

    // vulkan's bitpacking of some layouts puts alpha in the low bits, which is not our 'standard'
    // layout and is not representable in our resource formats
    if(params.standardLayout)
    {
      if(imCreateInfo.format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 ||
         imCreateInfo.format == VK_FORMAT_B4G4R4A4_UNORM_PACK16)
      {
        uint16_t *ptr = (uint16_t *)data.data();

        for(uint32_t i = 0; i < dataSize; i += sizeof(uint16_t))
        {
          const uint16_t val = *ptr;
          *ptr = (val >> 4) | ((val & 0xf) << 12);
          ptr++;
        }
      }
      else if(imCreateInfo.format == VK_FORMAT_R5G5B5A1_UNORM_PACK16 ||
              imCreateInfo.format == VK_FORMAT_B5G5R5A1_UNORM_PACK16)
      {
        uint16_t *ptr = (uint16_t *)data.data();

        for(uint32_t i = 0; i < dataSize; i += sizeof(uint16_t))
        {
          const uint16_t val = *ptr;
          *ptr = (val >> 1) | ((val & 0x1) << 15);
          ptr++;
        }
      }
    }
  }

  vt->UnmapMemory(Unwrap(dev), readbackMem);

  // clean up temporary objects
  vt->DestroyBuffer(Unwrap(dev), readbackBuf, NULL);
  vt->FreeMemory(Unwrap(dev), readbackMem, NULL);

  if(tmpImage != VK_NULL_HANDLE)
  {
    GetResourceManager()->ReleaseWrappedResource(wrappedTmpImage, true);
    vt->DestroyImage(Unwrap(dev), tmpImage, NULL);
    vt->FreeMemory(Unwrap(dev), tmpMemory, NULL);
  }

  if(tmpFB != NULL)
  {
    if(IsStencilFormat(imInfo.format))
      numFBs *= 2;

    for(uint32_t i = 0; i < numFBs; i++)
    {
      vt->DestroyFramebuffer(Unwrap(dev), tmpFB[i], NULL);
      vt->DestroyImageView(Unwrap(dev), tmpView[i], NULL);
    }
    delete[] tmpFB;
    delete[] tmpView;
    vt->DestroyRenderPass(Unwrap(dev), tmpRP, NULL);
    vt->DestroyRenderPass(Unwrap(dev), tmpRPStencil, NULL);
  }
}

void VulkanReplay::SetCustomShaderIncludes(const rdcarray<rdcstr> &directories)
{
}

void VulkanReplay::BuildCustomShader(ShaderEncoding sourceEncoding, const bytebuf &source,
                                     const rdcstr &entry, const ShaderCompileFlags &compileFlags,
                                     ShaderStage type, ResourceId &id, rdcstr &errors)
{
  if(sourceEncoding == ShaderEncoding::GLSL)
  {
    rdcstr sourceText = InsertSnippetAfterVersion(ShaderType::Vulkan, (const char *)source.data(),
                                                  source.count(), GLSL_CUSTOM_PREFIX);

    bytebuf patchedSource;
    patchedSource.assign((byte *)sourceText.begin(), sourceText.size());

    return BuildTargetShader(sourceEncoding, patchedSource, entry, compileFlags, type, id, errors);
  }

  BuildTargetShader(sourceEncoding, source, entry, compileFlags, type, id, errors);
}

void VulkanReplay::FreeCustomShader(ResourceId id)
{
  if(id == ResourceId())
    return;

  m_pDriver->ReleaseResource(GetResourceManager()->GetResource(id));
}

ResourceId VulkanReplay::ApplyCustomShader(TextureDisplay &display)
{
  if(display.customShaderId == ResourceId() || display.resourceId == ResourceId())
    return ResourceId();

  VulkanCreationInfo::Image &iminfo = m_pDriver->m_CreationInfo.m_Image[display.resourceId];

  GetDebugManager()->CreateCustomShaderTex(iminfo.extent.width, iminfo.extent.height,
                                           display.subresource.mip);

  int oldW = m_DebugWidth, oldH = m_DebugHeight;

  m_DebugWidth = RDCMAX(1U, iminfo.extent.width);
  m_DebugHeight = RDCMAX(1U, iminfo.extent.height);

  TextureDisplay disp;
  disp.red = disp.green = disp.blue = disp.alpha = true;
  disp.flipY = false;
  disp.xOffset = 0.0f;
  disp.yOffset = 0.0f;
  disp.customShaderId = display.customShaderId;
  disp.resourceId = display.resourceId;
  disp.typeCast = display.typeCast;
  disp.hdrMultiplier = -1.0f;
  disp.linearDisplayAsGamma = false;
  disp.subresource = display.subresource;
  disp.overlay = DebugOverlay::NoOverlay;
  disp.rangeMin = 0.0f;
  disp.rangeMax = 1.0f;
  disp.rawOutput = false;
  disp.scale = 1.0f;

  VkClearValue clearval = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
  VkRenderPassBeginInfo rpbegin = {
      VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      NULL,
      Unwrap(GetDebugManager()->GetCustomRenderpass()),
      Unwrap(GetDebugManager()->GetCustomFramebuffer()),
      {{
           0,
           0,
       },
       {RDCMAX(1U, iminfo.extent.width >> display.subresource.mip),
        RDCMAX(1U, iminfo.extent.height >> display.subresource.mip)}},
      1,
      &clearval,
  };

  LockedConstImageStateRef imageState = m_pDriver->FindConstImageState(display.resourceId);
  if(!imageState)
  {
    RDCWARN("Could not find image info for image %s", ToStr(display.resourceId).c_str());
    return ResourceId();
  }
  if(!imageState->isMemoryBound)
    return ResourceId();

  RenderTextureInternal(disp, *imageState, rpbegin, eTexDisplay_MipShift);

  m_DebugWidth = oldW;
  m_DebugHeight = oldH;

  return GetResID(GetDebugManager()->GetCustomTexture());
}

rdcarray<ShaderSourcePrefix> VulkanReplay::GetCustomShaderSourcePrefixes()
{
  // this is a complete hack, since we *do* want to define a prefix for GLSL. However GLSL sucks
  // and has the #version as the first thing, so we can't do a simple prepend of some defines.
  // Instead we will return no prefix and insert our own in BuildCustomShader if we see GLSL
  // coming in.
  // For SPIR-V no prefix is needed (or possible)
  // For HLSL however we define our HLSL prefix so that custom-compiled HLSL to SPIR-V gets the
  // right binding and helper definitions
  return {
      {ShaderEncoding::HLSL, HLSL_CUSTOM_PREFIX},
      {ShaderEncoding::Slang, HLSL_CUSTOM_PREFIX},
  };
}

void VulkanReplay::BuildTargetShader(ShaderEncoding sourceEncoding, const bytebuf &source,
                                     const rdcstr &entry, const ShaderCompileFlags &compileFlags,
                                     ShaderStage type, ResourceId &id, rdcstr &errors)
{
  rdcarray<uint32_t> spirv;

  if(sourceEncoding == ShaderEncoding::GLSL)
  {
    rdcspv::ShaderStage stage = rdcspv::ShaderStage::Invalid;

    switch(type)
    {
      case ShaderStage::Vertex: stage = rdcspv::ShaderStage::Vertex; break;
      case ShaderStage::Hull: stage = rdcspv::ShaderStage::TessControl; break;
      case ShaderStage::Domain: stage = rdcspv::ShaderStage::TessEvaluation; break;
      case ShaderStage::Geometry: stage = rdcspv::ShaderStage::Geometry; break;
      case ShaderStage::Pixel: stage = rdcspv::ShaderStage::Fragment; break;
      case ShaderStage::Compute: stage = rdcspv::ShaderStage::Compute; break;
      case ShaderStage::Task: stage = rdcspv::ShaderStage::Task; break;
      case ShaderStage::Mesh: stage = rdcspv::ShaderStage::Mesh; break;
      default:
        RDCERR("Unexpected type in BuildShader!");
        id = ResourceId();
        return;
    }

    rdcarray<rdcstr> sources;
    sources.push_back(rdcstr((char *)source.begin(), source.size()));

    rdcspv::CompilationSettings settings(rdcspv::InputLanguage::VulkanGLSL, stage);

    rdcstr output = rdcspv::Compile(settings, sources, spirv);

    if(spirv.empty())
    {
      id = ResourceId();
      errors = output;
      return;
    }
  }
  else
  {
    spirv.resize(source.size() / 4);
    memcpy(&spirv[0], source.data(), source.size());
  }

  VkShaderModuleCreateInfo modinfo = {
      VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      NULL,
      0,
      spirv.size() * sizeof(uint32_t),
      &spirv[0],
  };

  VkShaderModule module;
  VkResult vkr = m_pDriver->vkCreateShaderModule(m_pDriver->GetDev(), &modinfo, NULL, &module);
  CHECK_VKR(m_pDriver, vkr);

  id = GetResID(module);
}

void VulkanReplay::FreeTargetResource(ResourceId id)
{
  if(id == ResourceId())
    return;

  // destroy associated shader object if it exists, remove map entry
  auto it = m_ModuleIDToShaderObject.find(id);
  if(it != m_ModuleIDToShaderObject.end())
  {
    m_pDriver->ReleaseResource(GetResourceManager()->GetResource(GetResID(it->second)));
    m_ModuleIDToShaderObject.erase(it);
  }

  m_pDriver->ReleaseResource(GetResourceManager()->GetResource(id));
}

void VulkanReplay::ClearReplayCache()
{
  ClearPostVSCache();
  ClearFeedbackCache();
}

void VulkanReplay::ReloadShaderDebugInformation()
{
  m_pDriver->ReloadShaderDebugInformation();
  ClearReplayCache();
}

void VulkanReplay::ReplaceResource(ResourceId from, ResourceId to)
{
  // remove existing shader replacement
  m_pDriver->GetResourceManager()->RemoveReplacement(from);

  // if replacing a shader object, create replacement now and override the provided module ID
  ModifyReplacementIfShaderEXT(from, to);

  // replace the shader module or shader object
  m_pDriver->GetResourceManager()->ReplaceResource(from, to);

  // now update any derived resources
  RefreshDerivedReplacements();

  ClearPostVSCache();
  ClearFeedbackCache();
}

void VulkanReplay::RemoveReplacement(ResourceId id)
{
  if(m_pDriver->GetResourceManager()->HasReplacement(id))
  {
    m_pDriver->GetResourceManager()->RemoveReplacement(id);

    RefreshDerivedReplacements();

    ClearPostVSCache();
    ClearFeedbackCache();
  }
}

void VulkanReplay::RefreshDerivedReplacements()
{
  VkDevice dev = m_pDriver->GetDev();

  VulkanResourceManager *rm = m_pDriver->GetResourceManager();

  // we defer deletes of old replaced resources since it will invalidate elements in the vector
  // we're iterating
  rdcarray<VkPipeline> deletequeue;

  // remake and replace any pipelines that reference a replaced shader
  for(auto it = m_pDriver->m_CreationInfo.m_Pipeline.begin();
      it != m_pDriver->m_CreationInfo.m_Pipeline.end(); ++it)
  {
    ResourceId pipesrcid = it->first;
    const VulkanCreationInfo::Pipeline &pipeInfo = it->second;

    // only for graphics pipelines
    if(pipeInfo.graphicsPipe)
    {
      // don't replace incomplete pipeline libraries (we already pull the full state into the final
      // pipeline, so these are not used in replay; the libraries contain invalid dummy data for the
      // non-available parts)
      if(!(pipeInfo.availStages & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) ||
         !(pipeInfo.availStages & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) ||
         !(pipeInfo.availStages & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) ||
         !(pipeInfo.availStages & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT))
      {
        continue;
      }
    }

    ResourceId origsrcid = pipesrcid;

    // only look at pipelines from the capture, no replay-time programs.
    if(ResourceIDGen::IsReplayOnlyID(pipesrcid))
      continue;

    // if this pipeline has a replacement, remove it and delete the program generated for it
    if(rm->HasReplacement(origsrcid))
    {
      deletequeue.push_back(rm->GetHandle<VkPipeline>(origsrcid));

      rm->RemoveReplacement(origsrcid);
    }

    bool usesReplacedShader = false;
    for(size_t i = 0; i < ARRAY_COUNT(it->second.shaders); i++)
    {
      if(rm->HasReplacement(it->second.shaders[i].module))
      {
        usesReplacedShader = true;
        break;
      }
    }

    // if there are replaced shaders in use, create a new pipeline with any/all replaced shaders.
    if(usesReplacedShader)
    {
      VkPipeline pipe = VK_NULL_HANDLE;

      // check if this is a graphics or compute pipeline
      if(pipeInfo.graphicsPipe)
      {
        VkGraphicsPipelineCreateInfo pipeCreateInfo;
        m_pDriver->GetShaderCache()->MakeGraphicsPipelineInfo(pipeCreateInfo, it->first);

        rdcarray<rdcstr> entrynames;
        entrynames.reserve(pipeCreateInfo.stageCount);

        // replace the modules by going via the live ID to pick up any replacements
        for(uint32_t i = 0; i < pipeCreateInfo.stageCount; i++)
        {
          VkPipelineShaderStageCreateInfo &sh =
              (VkPipelineShaderStageCreateInfo &)pipeCreateInfo.pStages[i];

          ResourceId shadId = rm->GetUnreplacedID(GetResID(sh.module));

          sh.module = rm->GetHandle<VkShaderModule>(shadId);

          if(rm->HasReplacement(shadId))
          {
            rdcarray<ShaderEntryPoint> entries =
                m_pDriver->m_CreationInfo.m_ShaderModule[GetResID(sh.module)].spirv.EntryPoints();
            if(entries.size() > 1)
            {
              if(entries.contains({sh.pName, ShaderStage(StageIndex(sh.stage))}))
              {
                // nothing to do!
              }
              else
              {
                RDCWARN(
                    "Multiple entry points in edited shader, none matching original, using first "
                    "one '%s'",
                    entries[0].name.c_str());
                entrynames.push_back(entries[0].name);
                sh.pName = entrynames.back().c_str();
              }
            }
            else
            {
              entrynames.push_back(entries[0].name);
              sh.pName = entrynames.back().c_str();
            }
          }
        }

        // if we have pipeline executable properties, capture the data
        if(m_pDriver->GetExtensions(NULL).ext_KHR_pipeline_executable_properties)
        {
          uint64_t flags = GetPipelineCreateFlags(&pipeCreateInfo);
          flags |= (VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                    VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);
          SetPipelineCreateFlags(&pipeCreateInfo, flags);
        }

        // create the new graphics pipeline
        VkResult vkr = m_pDriver->vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipeCreateInfo,
                                                            NULL, &pipe);
        CHECK_VKR(m_pDriver, vkr);
      }
      else
      {
        VkComputePipelineCreateInfo pipeCreateInfo;
        m_pDriver->GetShaderCache()->MakeComputePipelineInfo(pipeCreateInfo, it->first);

        // replace the module by going via the live ID to pick up any replacements
        VkPipelineShaderStageCreateInfo &sh = pipeCreateInfo.stage;
        ResourceId shadId = pipeInfo.shaders[5].module;
        sh.module = rm->GetHandle<VkShaderModule>(shadId);

        rdcarray<ShaderEntryPoint> entries;

        if(rm->HasReplacement(shadId))
        {
          entries = m_pDriver->m_CreationInfo.m_ShaderModule[GetResID(sh.module)].spirv.EntryPoints();
          if(entries.size() > 1)
          {
            if(entries.contains({sh.pName, ShaderStage(StageIndex(sh.stage))}))
            {
              // nothing to do!
            }
            else
            {
              RDCWARN(
                  "Multiple entry points in edited shader, none matching original, using first "
                  "one '%s'",
                  entries[0].name.c_str());
              sh.pName = entries[0].name.c_str();
            }
          }
          else
          {
            sh.pName = entries[0].name.c_str();
          }
        }

        // if we have pipeline executable properties, capture the data
        if(m_pDriver->GetExtensions(NULL).ext_KHR_pipeline_executable_properties)
        {
          uint64_t flags = GetPipelineCreateFlags(&pipeCreateInfo);
          flags |= (VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                    VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);
          SetPipelineCreateFlags(&pipeCreateInfo, flags);
        }

        // create the new compute pipeline
        VkResult vkr = m_pDriver->vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeCreateInfo,
                                                           NULL, &pipe);
        CHECK_VKR(m_pDriver, vkr);
      }

      // remove the replacements
      rm->ReplaceResource(origsrcid, GetResID(pipe));
    }
  }

  for(VkPipeline pipe : deletequeue)
    m_pDriver->vkDestroyPipeline(dev, pipe, NULL);
}

void VulkanReplay::ModifyReplacementIfShaderEXT(ResourceId from, ResourceId &to)
{
  // identify whether the original resource is a shader object
  ResourceId shaderId = from;
  auto shadObj = m_pDriver->m_CreationInfo.m_ShaderObject.find(shaderId);

  if(shaderId != ResourceId() && shadObj != m_pDriver->m_CreationInfo.m_ShaderObject.end())
  {
    // use existing replacement when available
    auto it = m_ModuleIDToShaderObject.find(to);
    if(it != m_ModuleIDToShaderObject.end())
    {
      to = GetResID(it->second);
      return;
    }

    // get original shader object create info
    VkShaderCreateInfoEXT shadCreateInfo = {};
    m_pDriver->GetShaderCache()->MakeShaderObjectInfo(shadCreateInfo, shaderId);

    // use the module SPIR-V
    rdcspv::Reflector &spirv = m_pDriver->m_CreationInfo.m_ShaderModule[to].spirv;
    rdcarray<ShaderEntryPoint> entries = spirv.EntryPoints();

    if(entries.size() > 1)
    {
      if(entries.contains({shadCreateInfo.pName, ShaderStage(StageIndex(shadCreateInfo.stage))}))
      {
        // nothing to do!
      }
      else
      {
        RDCWARN(
            "Multiple entry points in edited shader, none matching original, using first "
            "one '%s'",
            entries[0].name.c_str());
        shadCreateInfo.pName = entries[0].name.c_str();
      }
    }
    else
    {
      shadCreateInfo.pName = entries[0].name.c_str();
    }

    shadCreateInfo.pCode = spirv.GetSPIRV().data();
    shadCreateInfo.codeSize = spirv.GetSPIRV().byteSize();

    // create the new shader object
    VkShaderEXT shad = VK_NULL_HANDLE;
    VkResult vkr =
        m_pDriver->vkCreateShadersEXT(m_pDriver->GetDev(), 1, &shadCreateInfo, NULL, &shad);
    CHECK_VKR(m_pDriver, vkr);

    // overwrite the replacement resource ID
    m_ModuleIDToShaderObject[to] = shad;
    to = GetResID(shad);
  }
}

ResourceId VulkanReplay::CreateProxyTexture(const TextureDescription &templateTex)
{
  VULKANNOTIMP("CreateProxyTexture");
  return ResourceId();
}

void VulkanReplay::SetProxyTextureData(ResourceId texid, const Subresource &sub, byte *data,
                                       size_t dataSize)
{
  VULKANNOTIMP("SetProxyTextureData");
}

bool VulkanReplay::IsTextureSupported(const TextureDescription &tex)
{
  return true;
}

bool VulkanReplay::NeedRemapForFetch(const ResourceFormat &format)
{
  return false;
}

ResourceId VulkanReplay::CreateProxyBuffer(const BufferDescription &templateBuf)
{
  VULKANNOTIMP("CreateProxyBuffer");
  return ResourceId();
}

void VulkanReplay::SetProxyBufferData(ResourceId bufid, byte *data, size_t dataSize)
{
  VULKANNOTIMP("SetProxyTextureData");
}

RDResult Vulkan_CreateReplayDevice(RDCFile *rdc, const ReplayOptions &opts, IReplayDriver **driver)
{
  RDCDEBUG("Creating a VulkanReplay replay device");

  // disable the layer env var, just in case the user left it set from a previous capture run
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, RENDERDOC_VULKAN_LAYER_VAR, "0"));

  // disable buggy and user-hostile NV optimus layer, which can completely delete physical devices
  // (not just rearrange them) and cause problems between capture and replay.
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_LAYER_NV_OPTIMUS_1", ""));

  // RTSS layer is buggy, disable it to avoid bug reports that are caused by it
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_RTSS_LAYER", "1"));

  // OBS's layer causes crashes, disable it too.
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_VULKAN_OBS_CAPTURE", "1"));

  // OverWolf is some shitty software that forked OBS and changed the layer value
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_VULKAN_OW_OBS_CAPTURE", "1"));

  // buggy program AgaueEye which also doesn't have a proper layer configuration. As a result
  // this is likely to have side-effects but probably also on other buggy layers that duplicate
  // sample code without even changing the layer json
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_SAMPLE_LAYER", "1"));

  // buggy overlay gamepp
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_GAMEPP_LAYER", "1"));

  // buggy wegame cross overlay
  Process::RegisterEnvironmentModification(EnvironmentModification(
      EnvMod::Set, EnvSep::NoSep, "DISABLE_VK_LAYER_TENCENT_wegame_cross_overlay_1", "1"));

  // mesa device select layer crashes when it calls GPDP2 inside vkCreateInstance, which fails on
  // the current loader.
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "NODEVICE_SELECT", "1"));

  Process::RegisterEnvironmentModification(EnvironmentModification(
      EnvMod::Set, EnvSep::NoSep, "DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1", "1"));

  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "VK_LAYER_bandicam_helper_DEBUG_1", "1"));

  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_VK_LAYER_reshade_1", "1"));

  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_VK_LAYER_GPUOpen_GRS", "1"));

  // fpsmon not only has a buggy layer but it also picks an absurdly generic disable environment
  // variable :(. Hopefully no other program picks this, or if it does then it's probably not a
  // bad thing to disable too
  Process::RegisterEnvironmentModification(
      EnvironmentModification(EnvMod::Set, EnvSep::NoSep, "DISABLE_LAYER", "1"));

  Process::ApplyEnvironmentModification();

  void *module = LoadVulkanLibrary();

  if(module == NULL)
  {
    RETURN_ERROR_RESULT(ResultCode::APIInitFailed, "Failed to load vulkan library");
  }

  VkInitParams initParams;

  uint64_t ver = VkInitParams::CurrentVersion;

  // if we have an RDCFile, open the frame capture section and serialise the init params.
  // if not, we're creating a proxy-capable device so use default-initialised init params.
  if(rdc)
  {
    int sectionIdx = rdc->SectionIndex(SectionType::FrameCapture);

    if(sectionIdx < 0)
      RETURN_ERROR_RESULT(ResultCode::FileCorrupted, "File does not contain captured API data");

    ver = rdc->GetSectionProperties(sectionIdx).version;

    if(!VkInitParams::IsSupportedVersion(ver))
    {
      RETURN_ERROR_RESULT(ResultCode::APIIncompatibleVersion,
                          "Vulkan capture is incompatible version %llu, newest supported by this "
                          "build of RenderDoc is %llu",
                          ver, VkInitParams::CurrentVersion);
    }

    StreamReader *reader = rdc->ReadSection(sectionIdx);

    ReadSerialiser ser(reader, Ownership::Stream);

    ser.SetVersion(ver);

    SystemChunk chunk = ser.ReadChunk<SystemChunk>();

    if(chunk != SystemChunk::DriverInit)
    {
      RETURN_ERROR_RESULT(ResultCode::FileCorrupted,
                          "Expected to get a DriverInit chunk, instead got %u", chunk);
    }

    SERIALISE_ELEMENT(initParams);

    if(ser.IsErrored())
    {
      return ser.GetError();
    }
  }

  InitReplayTables(module);

  const bool isProxy = (rdc == NULL);

  AMDRGPControl *rgp = NULL;

  if(!isProxy)
  {
    rgp = new AMDRGPControl();

    if(!rgp->Initialised())
      SAFE_DELETE(rgp);
  }

  WrappedVulkan *vk = new WrappedVulkan();

  VulkanReplay *replay = vk->GetReplay();
  replay->SetProxy(isProxy);

  RDResult status = vk->Initialise(initParams, ver, opts);

  if(status != ResultCode::Succeeded)
  {
    SAFE_DELETE(rgp);

    delete vk;
    return status;
  }

  RDCLOG("Created device.");
  replay->SetRGP(rgp);

  *driver = (IReplayDriver *)replay;

  replay->GetInitialDriverVersion();

  return ResultCode::Succeeded;
}

struct VulkanDriverRegistration
{
  VulkanDriverRegistration()
  {
    RenderDoc::Inst().RegisterReplayProvider(RDCDriver::Vulkan, &Vulkan_CreateReplayDevice);
    RenderDoc::Inst().SetVulkanLayerCheck(&VulkanReplay::CheckVulkanLayer);
    RenderDoc::Inst().SetVulkanLayerInstall(&VulkanReplay::InstallVulkanLayer);
  }
};

static VulkanDriverRegistration VkDriverRegistration;

RDResult Vulkan_ProcessStructured(RDCFile *rdc, SDFile &output)
{
  WrappedVulkan vulkan;

  int sectionIdx = rdc->SectionIndex(SectionType::FrameCapture);

  if(sectionIdx < 0)
    RETURN_ERROR_RESULT(ResultCode::FileCorrupted, "File does not contain captured API data");

  vulkan.SetStructuredExport(rdc->GetSectionProperties(sectionIdx).version);
  RDResult status = vulkan.ReadLogInitialisation(rdc, true);

  if(status == ResultCode::Succeeded)
    vulkan.GetStructuredFile()->Swap(output);

  return status;
}

static StructuredProcessRegistration VulkanProcessRegistration(RDCDriver::Vulkan,
                                                               &Vulkan_ProcessStructured);

#if ENABLED(ENABLE_UNIT_TESTS)
#undef None
#undef Always
#include "catch/catch.hpp"

TEST_CASE("Capture export distinguishes command-buffer recordings", "[vulkan][capture-export]")
{
  SDFile file;
  ResourceId cmd = ResourceIDGen::GetNextCaptureID(ResourceId());
  ResourceId bakedA = ResourceIDGen::GetNextCaptureID(cmd);
  ResourceId bakedB = ResourceIDGen::GetNextCaptureID(bakedA);
  auto recording = [&](ResourceId baked) {
    SDChunk *begin = new SDChunk("begin"_lit);
    begin->metadata.chunkID = (uint32_t)VulkanChunk::vkBeginCommandBuffer;
    begin->AddAndOwnChild(makeSDResourceId("CommandBuffer"_lit, cmd));
    begin->AddAndOwnChild(makeSDResourceId("BakedCommandBuffer"_lit, baked));
    file.chunks.push_back(begin);
    SDChunk *draw = new SDChunk("draw"_lit);
    draw->metadata.chunkID = (uint32_t)VulkanChunk::vkCmdDraw;
    draw->AddAndOwnChild(makeSDResourceId("commandBuffer"_lit, cmd));
    file.chunks.push_back(draw);
    SDChunk *end = new SDChunk("end"_lit);
    end->metadata.chunkID = (uint32_t)VulkanChunk::vkEndCommandBuffer;
    end->AddAndOwnChild(makeSDResourceId("BakedCommandBuffer"_lit, baked));
    file.chunks.push_back(end);
  };
  recording(bakedA);
  recording(bakedB);
  std::set<uint32_t> required;
  ResourceId original, baked;
  CHECK(GatherRequiredCommandBufferChunks(file, {1}, required, original, baked));
  CHECK(original == cmd);
  CHECK(baked == bakedA);
  CHECK(required == std::set<uint32_t>({0, 2}));
  required.clear();
  CHECK(GatherRequiredCommandBufferChunks(file, {4}, required, original, baked));
  CHECK(baked == bakedB);
  CHECK(required == std::set<uint32_t>({3, 5}));
  required.clear();
  CHECK_FALSE(GatherRequiredCommandBufferChunks(file, {1, 4}, required, original, baked));
}

TEST_CASE("Capture export reserves IDs outside the replay namespace", "[vulkan][capture-export]")
{
  ResourceIDGen::SetReplayResourceIDs();
  SDFile file;
  ResourceId captured = ResourceIDGen::GetNextCaptureID(ResourceId());
  SDChunk *chunk = new SDChunk("resources"_lit);
  chunk->AddAndOwnChild(makeSDResourceId("captured"_lit, captured));
  chunk->AddAndOwnChild(makeSDResourceId("internal"_lit, ResourceIDGen::GetNewUniqueID()));
  file.chunks.push_back(chunk);
  ResourceId exported = ResourceIDGen::GetNextCaptureID(LastCaptureResourceId(file));
  CHECK(captured < exported);
  CHECK_FALSE(ResourceIDGen::IsReplayOnlyID(exported));
  chunk->AddAndOwnChild(makeSDResourceId("exported"_lit, exported));
  CHECK(LastCaptureResourceId(file) == exported);
}
#endif
