// src/program/serve/media_size.hpp - what a request's pictures and videos weigh, in the prompt tokens they make: the server
// orders its waiting requests by it (docs/architecture/serving.md).
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/vision/video.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// A picture command's paths, quoted where one holds a space; false: malformed, or none.
bool command_words(const std::string& cmd, std::vector<std::string>& words);

/// The file's bytes, the first `most` of them; false: none.
bool read_file(const std::string& path, std::vector<uint8_t>& bytes, size_t most = SIZE_MAX);

/// The prompt tokens a picture makes, from the size in its header; 0: not known.
int picture_tokens(const basalt::model::ModelSession& session, const std::string& path);

/// The prompt tokens `groups` two-frame groups of a video make.
inline int64_t group_tokens(int groups, basalt::model::ImageGrid grid) { return (int64_t) groups * grid.nx * grid.ny; }

/// An ENCV command's paths, and its options over the model's own; false with `err` as parse_encv.
bool video_request(const basalt::model::ModelSession& session, const std::string& cmd, std::string& video, std::string& output,
                   basalt::vision::VideoOptions& options, std::string& err);

/// The prompt tokens an ENCV command's video makes, from what its file says before it is decoded; 0: not known.
int64_t video_tokens(const basalt::model::ModelSession& session, const std::string& cmd);

}  // namespace basalt::program::serve
