// A Decisions loop: a QQuickRhiItem whose texture Rust draws one of a box's frames into (mm_app_render_loop,
// crates/mm-app/src/loops.rs). It has no logic: `loopKey` names the loop (store.call("loop_frames") gives it),
// `hold` >= 0 shows that frame (the pointer scrubbing), and `shown` is the frame of the loop on screen, -1 before
// the first is ready: the page draws that frame's boxes over it. It redraws every display frame while it has a loop.
#pragma once
#include <QQuickRhiItem>
#include <QTimer>

class LoopItem : public QQuickRhiItem {
    Q_OBJECT
    Q_PROPERTY(QString loopKey READ loopKey WRITE setLoopKey NOTIFY loopKeyChanged)
    Q_PROPERTY(int hold READ hold WRITE setHold NOTIFY holdChanged)
    Q_PROPERTY(int shown READ shown NOTIFY shownChanged)
    Q_PROPERTY(QString renderError READ renderError NOTIFY renderErrorChanged)
public:
    explicit LoopItem(QQuickItem *parent = nullptr);
    QQuickRhiItemRenderer *createRenderer() override;

    QString loopKey() const { return m_key; }
    void setLoopKey(const QString &k);
    int hold() const { return m_hold; }
    void setHold(int h);
    int shown() const { return m_shown; }
    void setShown(int s);
    QString renderError() const { return m_err; }
    void setRenderError(const QString &e);

signals:
    void loopKeyChanged();
    void holdChanged();
    void shownChanged();
    void renderErrorChanged();

private:
    void tick();
    QString m_key, m_err;
    int m_hold = -1, m_shown = -1;
    QTimer m_timer;
};
