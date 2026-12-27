// tests/program/media_size_test.cpp - what pictures and videos weigh before they are encoded (CPU only): a picture by the
// size in its header, one without a readable header not known, a video by the request's sampling over the model's own.
#include "media_size.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    int image_tokens(int w, int h) const override { return w * h / 1024; }
    mutable std::string asked;
    int video_tokens(const std::string& path, double fps, int max_frames) const override {
        asked = path + " " + std::to_string((int) fps) + " " + std::to_string(max_frames);
        return 270;
    }
};

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "basalt media size";
    fs::create_directories(dir);
    const auto file = [&](const char* name, const std::string& bytes) {
        std::ofstream(dir / name, std::ios::binary) << bytes;
        return (dir / name).generic_string();
    };
    const auto gif = [&](const char* name, int w, int h) {   // the header alone
        return file(name, std::string("GIF89a") + (char) (w & 255) + (char) (w >> 8) + (char) (h & 255) + (char) (h >> 8) + std::string(3, '\0'));
    };
    const FakeSession session;
    CHECK(picture_tokens(session, gif("icon.gif", 64, 64)) == 4);
    CHECK(picture_tokens(session, gif("a1.gif", 7016, 4961)) == 7016 * 4961 / 1024);
    CHECK(picture_tokens(session, file("not-a-picture", "x")) == 0);
    CHECK(picture_tokens(session, (dir / "missing.gif").generic_string()) == 0);

    CHECK(video_tokens(session, "ENCV clip.vid clip.part fps=3.0 max_frames=8") == 270 && session.asked == "clip.vid 3 8");
    CHECK(video_tokens(session, "ENCV clip.vid clip.part") == 270 && session.asked == "clip.vid 0 768");
    CHECK(video_tokens(session, "ENCV clip.vid") == 0);
    CHECK(group_tokens(240, {20, 13}) == 62400);

    std::vector<std::string> words;
    CHECK(command_words("ENCSIZE a.png \"b c.png\"", words) && words == std::vector<std::string>({"a.png", "b c.png"}));
    words.clear();
    CHECK(!command_words("ENCSIZE", words));
    CHECK(!command_words("ENCSIZE \"a.png", words));

    std::error_code ec;
    fs::remove_all(dir, ec);
    if (g_fail) return 1;
    std::printf("media_size_test: ok\n");
    return 0;
}
