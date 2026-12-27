// src/program/serve/media_size.cpp - see media_size.hpp.
#include "media_size.hpp"
#include "state.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cctype>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace basalt::program::serve {

bool command_words(const std::string& cmd, std::vector<std::string>& words) {
    std::istringstream in(cmd);
    std::string word;
    in >> word;
    for (;;) {
        in >> std::ws;
        if (in.eof()) return !words.empty();
        if (!(in >> std::quoted(word)) || word.empty()) return false;
        const int next = in.peek();
        if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<unsigned char>(next))) return false;
        words.push_back(word);
    }
}

bool read_file(const std::string& path, std::vector<uint8_t>& bytes, size_t most) {
    if (std::FILE* fi = basalt::platform::open_file_utf8(path, "rb")) {
        uint8_t buf[16384];
        for (size_t got = 0; bytes.size() < most && (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
            bytes.insert(bytes.end(), buf, buf + got);
        std::fclose(fi);
    }
    return !bytes.empty();
}

int picture_tokens(const basalt::model::ModelSession& session, const std::string& path) {
    for (const size_t most : {size_t{1} << 18, SIZE_MAX}) {   // a photo's own preview can stand before its size
        std::vector<uint8_t> bytes;
        basalt::vision::Size size;
        std::string err;
        if (!read_file(path, bytes, most)) return 0;
        if (basalt::vision::image_dimensions(bytes.data(), bytes.size(), size, err)) return session.image_tokens(size.w, size.h);
        if (bytes.size() < most) return 0;
    }
    return 0;
}

bool video_request(const basalt::model::ModelSession& session, const std::string& cmd, std::string& video, std::string& output,
                   basalt::vision::VideoOptions& options, std::string& err) {
    options.group_tokens = basalt::vision::Geometry{}.max_tokens;
    if (!session.reads_patches()) options.fps = 0;   // a request that names no rate takes the model processor's
    return basalt::vision::parse_encv(cmd, video, output, options, err);
}

int64_t video_tokens(const basalt::model::ModelSession& session, const std::string& cmd) {
    std::string video, output, err;
    basalt::vision::VideoOptions options;
    if (!video_request(session, cmd, video, output, options, err)) return 0;
    if (!session.reads_patches()) return session.video_tokens(video, options.fps, options.max_frames);
    basalt::vision::Size canvas;
    const int groups = basalt::vision::video_groups(video, options, canvas);
    return group_tokens(groups, {canvas.w / 32, canvas.h / 32});
}

void Runtime::media_sizes(const std::string& cmd) {
    std::vector<std::string> words;
    std::string reply = "ENCSIZE";
    if (cmd.rfind("ENCSIZE ENCV ", 0) == 0) reply += " " + std::to_string(video_tokens(slot_session(0), cmd.substr(8)));
    else if (command_words(cmd, words))
        for (const std::string& path : words) reply += " " + std::to_string(picture_tokens(slot_session(0), path));
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
