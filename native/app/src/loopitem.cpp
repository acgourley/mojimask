#include "loopitem.h"
#include "mmapi.h"
#include "store.h"
#include <rhi/qrhi.h>

// Runs on Qt's render thread.
class LoopRenderer : public QQuickRhiItemRenderer {
public:
    void initialize(QRhiCommandBuffer *) override {}
    void synchronize(QQuickRhiItem *it) override {
        item = static_cast<LoopItem *>(it);
        key = item->loopKey().toUtf8();
        hold = item->hold();
    }
    void render(QRhiCommandBuffer *) override {
        Store *s = Store::instance();
        if (!s || !s->app() || key.isEmpty() || !mmApi().render_loop) return;
        QRhi *r = rhi();
        QString err;
        int shown = -1;
        if (r->backend() != QRhi::Metal) {
            err = QStringLiteral("Qt Quick is not on Metal");
        } else {
            auto *nh = static_cast<const QRhiMetalNativeHandles *>(r->nativeHandles());
            QRhiTexture::NativeTexture nt = colorTexture()->nativeTexture();
            char buf[1024] = {0};
            shown = mmApi().render_loop(s->app(), key.constData(), nh->dev, nh->cmdQueue, reinterpret_cast<void *>(nt.object), hold, buf, sizeof buf);
            if (shown == -2) err = QString::fromUtf8(buf);
        }
        QPointer<LoopItem> it = item;
        if (shown != lastShown) {
            lastShown = shown;
            QMetaObject::invokeMethod(item, [it, shown] { if (it) it->setShown(shown); }, Qt::QueuedConnection);
        }
        if (err != lastErr) {
            lastErr = err;
            QMetaObject::invokeMethod(item, [it, err] { if (it) it->setRenderError(err); }, Qt::QueuedConnection);
        }
    }
    LoopItem *item = nullptr;
    QByteArray key;
    int hold = -1, lastShown = -1;
    QString lastErr;
};

LoopItem::LoopItem(QQuickItem *parent) : QQuickRhiItem(parent) {
    setColorBufferFormat(TextureFormat::RGBA8);
    m_timer.setInterval(16);
    connect(&m_timer, &QTimer::timeout, this, &LoopItem::tick);
}

QQuickRhiItemRenderer *LoopItem::createRenderer() { return new LoopRenderer; }

void LoopItem::tick() {
    // (not isVisible(): a loop is drawn through its picture's rounded mask, whose source item is hidden)
    if (!m_key.isEmpty() && window()) update();
}

void LoopItem::setLoopKey(const QString &k) {
    if (k == m_key) return;
    m_key = k;
    setShown(-1);
    if (k.isEmpty()) m_timer.stop(); else m_timer.start();
    emit loopKeyChanged();
    update();
}

void LoopItem::setHold(int h) {
    if (h == m_hold) return;
    m_hold = h;
    emit holdChanged();
    update();
}

void LoopItem::setShown(int s) {
    if (s == m_shown) return;
    m_shown = s;
    emit shownChanged();
}

void LoopItem::setRenderError(const QString &e) {
    if (e == m_err) return;
    m_err = e;
    if (!e.isEmpty()) Store::log(3, QStringLiteral("loop"), e);
    emit renderErrorChanged();
}
